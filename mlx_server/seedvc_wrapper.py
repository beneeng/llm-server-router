"""Seed-VC singing voice conversion (44.1 kHz, pitch conditioned), served by
`_audio_app.py` as POST /v1/audio/conversions.

Seed-VC is archived and no package: the env holds a checkout of a pinned commit
(`--source`). The pipeline below is that of its `app_svc.py`, with three
differences: weights are loaded strictly (upstream silently leaves missing ones
random), the input is padded so the output is not up to 12 ms short, and fp32
throughout (no autocast on Apple GPUs).

Runs in the isolated `seedvc` env.
"""
from __future__ import annotations

import concurrent.futures
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path

import numpy as np

import _audio_io as audio_io
from _audio_app import Loaded, create_app
from _audio_io import InputError
from _wrapper_base import base_parser, serve

RATE = 44100
HOP = 512
OVERLAP_FRAMES = 16
CONTEXT_FRAMES = RATE // HOP * 30  # the model's window, reference included
# (repo, revision) of everything the model loads.
DIT = ("Plachta/Seed-VC", "257283f9f41585055e8f858fba4fd044e5caed6e")
DIT_WEIGHTS = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
DIT_CONFIG = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
CAMPPLUS = ("funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede")
RMVPE = ("lj1995/VoiceConversionWebUI", "e6d0c1a17da07c33557852f9dfa2bd44cc75737d")
BIGVGAN = ("nvidia/bigvgan_v2_44khz_128band_512x", "95a9d1dcb12906c03edd938d77b9333d6ded7dfb")
WHISPER = ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")


def _fetch(source: tuple[str, str], filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(source[0], filename, revision=source[1])


def _stub_dac() -> None:
    """length_regulator.py imports a quantizer from `dac` that this model never
    uses; the package drags in a tree of old pins."""
    for name in ("dac", "dac.nn", "dac.nn.quantize"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["dac.nn.quantize"].VectorQuantize = None


_UNUSED = tuple(f"estimator.{name}." for name in (
    "t_embedder2", "conv1", "conv2", "wavenet", "final_layer", "res_projection"))


def load_strict(module, weights: dict, name: str) -> None:
    # `input_pos` is a position table that `setup_caches` rebuilds at the size we
    # ask for; the checkpoint's has another one.
    weights = {k.removeprefix("module."): v for k, v in weights.items() if not k.endswith("input_pos")}
    result = module.load_state_dict(weights, strict=False)
    # Constants the model computes when built, and layers of a wavenet output stage
    # that this checkpoint (an MLP output stage) carries but never uses. Upstream's
    # loader drops them silently; anything else is a real mismatch.
    missing = [k for k in result.missing_keys if not k.endswith((".freqs", "input_pos"))]
    unexpected = [k for k in result.unexpected_keys if not k.startswith(_UNUSED)]
    if missing or unexpected:
        raise RuntimeError(
            f"Seed-VC weights of {name} do not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")


def chunk_count(frames: int, window: int) -> int:
    if frames <= window:
        return 1
    return 1 + -(-(frames - window) // (window - OVERLAP_FRAMES))


class SeedVc:
    def __init__(self, source: Path):
        sys.path.insert(0, str(source))
        _stub_dac()
        import torch
        import yaml
        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, recursive_munch
        from modules.rmvpe import RMVPE as Rmvpe
        from transformers import AutoFeatureExtractor, WhisperModel

        self.torch = torch
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        config = yaml.safe_load(Path(_fetch(DIT, DIT_CONFIG)).read_text())
        params = recursive_munch(config["model_params"])
        params.dit_type = "DiT"
        self.model = build_model(params, stage="DiT")
        state = torch.load(_fetch(DIT, DIT_WEIGHTS), map_location="cpu", weights_only=True)["net"]
        for key in self.model:
            load_strict(self.model[key], state[key], key)
            self.model[key].eval().to(self.device)
        self.model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        self.speaker = CAMPPlus(feat_dim=80, embedding_size=192)
        self.speaker.load_state_dict(torch.load(
            _fetch(CAMPPLUS, "campplus_cn_common.bin"), map_location="cpu", weights_only=True))
        self.speaker.eval().to(self.device)

        vocoder = bigvgan.BigVGAN.from_pretrained(BIGVGAN[0], revision=BIGVGAN[1], use_cuda_kernel=False)
        vocoder.remove_weight_norm()
        self.vocoder = vocoder.eval().to(self.device)

        self.whisper = WhisperModel.from_pretrained(WHISPER[0], revision=WHISPER[1]).to(self.device).eval()
        del self.whisper.decoder
        self.features = AutoFeatureExtractor.from_pretrained(WHISPER[0], revision=WHISPER[1])

        spect = config["preprocess_params"]["spect_params"]
        mel_args = {
            "n_fft": spect["n_fft"], "win_size": spect["win_length"], "hop_size": spect["hop_length"],
            "num_mels": spect["n_mels"], "sampling_rate": config["preprocess_params"]["sr"],
            "fmin": spect.get("fmin", 0),
            "fmax": None if spect.get("fmax", "None") == "None" else 8000, "center": False,
        }
        assert mel_args["sampling_rate"] == RATE and mel_args["hop_size"] == HOP
        self.mel = lambda x: mel_spectrogram(x, **mel_args)
        self.f0 = Rmvpe(_fetch(RMVPE, "rmvpe.pt"), is_half=False, device=self.device).infer_from_audio

    def _content(self, waves_16k):
        """Whisper encoder features: what is said or sung, without the voice."""
        inputs = self.features([waves_16k.squeeze(0).cpu().numpy()], return_tensors="pt",
                               return_attention_mask=True, sampling_rate=16000)
        features = self.whisper._mask_input_features(
            inputs.input_features, attention_mask=inputs.attention_mask).to(self.device)
        hidden = self.whisper.encoder(features, return_dict=True).last_hidden_state
        return hidden[:, :waves_16k.size(-1) // 320 + 1]

    def _long_content(self, waves_16k):
        """Whisper sees 30 s at a time; longer audio in windows with 5 s overlap."""
        window, overlap = 16000 * 30, 16000 * 5
        if waves_16k.size(-1) <= window:
            return self._content(waves_16k)
        parts, buffer, at = [], None, 0
        while at < waves_16k.size(-1):
            if buffer is None:
                chunk = waves_16k[:, at:at + window]
                parts.append(self._content(chunk))
                at += window
            else:
                chunk = self.torch.cat([buffer, waves_16k[:, at:at + window - overlap]], dim=-1)
                parts.append(self._content(chunk)[:, 50 * 5:])
                at += chunk.size(-1) - overlap
            buffer = chunk[:, -overlap:]
        return self.torch.cat(parts, dim=1)

    def convert(self, source: Path, reference: Path, params: dict, seed: int,
                progress: Callable[[int, int], None]) -> tuple[np.ndarray, int]:
        import torchaudio

        torch = self.torch
        song = audio_io.decode(source, RATE, 1)[0]
        voice = audio_io.decode(reference, RATE, 1)[0]
        if len(song) < RATE // 2 or len(voice) < RATE:
            raise InputError("`file` needs at least 0.5 s of audio and `reference` at least 1 s")
        length = len(song)
        # The model works in whole frames of HOP samples and drops the rest.
        song = np.pad(song, (0, 2 * HOP - length % HOP))
        with torch.inference_mode():
            song_t = torch.from_numpy(song.copy())[None].to(self.device)
            voice_t = torch.from_numpy(voice.copy())[None].to(self.device)
            song_16k = torchaudio.functional.resample(song_t.cpu(), RATE, 16000).to(self.device)
            voice_16k = torchaudio.functional.resample(voice_t.cpu(), RATE, 16000).to(self.device)

            fbank = torchaudio.compliance.kaldi.fbank(
                voice_16k.cpu(), num_mel_bins=80, dither=0, sample_frequency=16000)
            style = self.speaker((fbank - fbank.mean(dim=0, keepdim=True))[None].to(self.device))

            voice_f0 = torch.from_numpy(self.f0(voice_16k[0], thred=0.03)).float().to(self.device)[None]
            song_f0 = torch.from_numpy(self.f0(song_16k[0], thred=0.03)).float().to(self.device)[None]
            voiced = song_f0 > 1
            if not (voice_f0 > 1).any():
                raise InputError("`reference` has no voiced sound; send a sample of someone speaking or singing")
            pitch = song_f0.clone()
            if params["auto_pitch"] and voiced.any():
                shift = (torch.log(voice_f0[voice_f0 > 1]).median().item()
                         - torch.log(song_f0[voiced]).median().item())
                pitch[voiced] = pitch[voiced] * float(np.exp(shift))
            if params["semitone_shift"]:
                pitch[voiced] = pitch[voiced] * 2 ** (params["semitone_shift"] / 12)

            song_mel = self.mel(song_t)
            voice_mel = self.mel(voice_t)
            frames = lambda mel: torch.LongTensor([mel.size(2)]).to(self.device)
            cond = self.model.length_regulator(
                self._long_content(song_16k), ylens=frames(song_mel), n_quantizers=3, f0=pitch)[0]
            prompt = self.model.length_regulator(
                self._content(voice_16k), ylens=frames(voice_mel), n_quantizers=3, f0=voice_f0)[0]

            torch.manual_seed(seed)
            window = CONTEXT_FRAMES - voice_mel.size(2)
            total = chunk_count(cond.size(1), window)
            overlap = OVERLAP_FRAMES * HOP
            fade = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
            pieces: list[np.ndarray] = []
            tail = None
            at = 0
            for index in range(total):
                progress(index, total)
                joined = torch.cat([prompt, cond[:, at:at + window]], dim=1)
                mel = self.model.cfm.inference(
                    joined, torch.LongTensor([joined.size(1)]).to(self.device), voice_mel, style, None,
                    params["steps"], inference_cfg_rate=params["cfg_rate"])[:, :, voice_mel.size(-1):]
                wave = self.vocoder(mel.float()).reshape(-1).cpu().numpy()
                if tail is not None:
                    wave[:overlap] = wave[:overlap] * fade[::-1] + tail * fade
                if index < total - 1:
                    tail = wave[-overlap:].copy()
                    wave = wave[:-overlap]
                    at += mel.size(2) - OVERLAP_FRAMES
                pieces.append(wave)
            progress(total, total)
        out = np.concatenate(pieces)[:length]
        return np.pad(out, (0, length - len(out)))[None].astype(np.float32), RATE


def main():
    parser = base_parser("Seed-VC voice conversion server")
    parser.add_argument("--family", choices=["seed-vc"], default="seed-vc")
    parser.add_argument("--source", type=Path, required=True, help="checkout of Seed-VC")
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    print("Loading Seed-VC", flush=True)
    engine = executor.submit(SeedVc, args.source).result()
    loaded = Loaded(args.model, "conversion", args.family, engine)
    print(f"Model loaded on {engine.device}. Starting server on {args.host}:{args.port}", flush=True)
    serve(create_app(loaded, executor), args.host, args.port)


if __name__ == "__main__":
    main()
