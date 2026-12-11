"""What each audio model family can do: the one source for the wrapper's request
validation and for the `audio` block of `GET /v1/models`.

A model opts in with `audio: {family: ...}` in models.yaml.

Imported by the router (as `mlx_server.audio_families`) and by the wrapper under
its isolated env (as `audio_families`), so stdlib only.

Only what the pinned mlx-audio really applies is listed: it accepts and then
ignores some arguments (`speed` on Qwen3-TTS, `ref_text` on VoxCPM2).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Param:
    type: str  # "number" | "integer"
    default: float
    min: float
    max: float


@dataclass(frozen=True)
class Family:
    task: str  # "speech" | "transcription" | "separation"
    params: dict[str, Param] = field(default_factory=dict)
    # ISO 639-1 codes `lang_code`/`language` may name. Empty: not restricted
    # (transcription) or no such field (speech models without a language switch).
    languages: tuple[str, ...] = ()
    # What the model is told for a code, where it does not take the code itself.
    language_names: dict[str, str] = field(default_factory=dict)
    voice_cloning: str | None = None  # None | "optional" | "required"
    ref_text: bool = False  # a transcript of the reference audio improves cloning
    seeded: bool = False
    # Limit of the audio input; for speech models of the reference audio.
    max_input_seconds: int | None = None
    # Longer texts would be cut off by the model's token limit. Splitting is the
    # client's job.
    max_input_chars: int | None = None


def _number(default: float, low: float, high: float) -> Param:
    return Param("number", default, low, high)


def _integer(default: int, low: int, high: int) -> Param:
    return Param("integer", default, low, high)


_QWEN_LANGUAGES = {
    "de": "german", "en": "english", "fr": "french", "es": "spanish", "it": "italian",
    "pt": "portuguese", "ru": "russian", "ja": "japanese", "ko": "korean", "zh": "chinese",
}

_CHATTERBOX_LANGUAGES = (
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms",
    "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
)

FAMILIES: dict[str, Family] = {
    "qwen3-tts": Family(
        task="speech",
        params={
            "temperature": _number(0.9, 0.1, 1.5),
            "top_p": _number(1.0, 0.1, 1.0),
            "top_k": _integer(50, 1, 100),
            # With `ref_text` the engine raises this to at least 1.5.
            "repetition_penalty": _number(1.05, 1.0, 2.0),
        },
        languages=tuple(_QWEN_LANGUAGES),
        language_names=_QWEN_LANGUAGES,
        voice_cloning="optional",
        ref_text=True,
        seeded=True,
        max_input_seconds=60,
        max_input_chars=3000,
    ),
    "chatterbox": Family(
        task="speech",
        params={
            "exaggeration": _number(0.5, 0.0, 1.0),
            "cfg_weight": _number(0.5, 0.0, 1.0),
            "temperature": _number(0.8, 0.1, 1.5),
            "top_p": _number(1.0, 0.1, 1.0),
            "min_p": _number(0.05, 0.0, 0.5),
            "repetition_penalty": _number(2.0, 1.0, 3.0),
        },
        languages=_CHATTERBOX_LANGUAGES,
        voice_cloning="required",  # the multilingual checkpoint has no default voice
        seeded=True,
        max_input_seconds=60,
        max_input_chars=500,  # the engine stops after about 40 s of speech
    ),
    "voxcpm2": Family(
        task="speech",
        params={
            "cfg_value": _number(2.0, 1.0, 5.0),
            "inference_timesteps": _integer(10, 4, 50),
        },
        voice_cloning="optional",
        seeded=True,
        max_input_seconds=60,
        max_input_chars=2000,
    ),
    "whisper": Family(task="transcription", max_input_seconds=3600),
    "mel-roformer": Family(task="separation", max_input_seconds=600),
}


def describe(name: str) -> dict:
    """The `audio` block of a model in `GET /v1/models`."""
    family = FAMILIES[name]
    out: dict = {"family": name, "task": family.task}
    if family.task == "speech":
        out["voice_cloning"] = family.voice_cloning
        out["ref_text"] = family.ref_text
        out["seed"] = family.seeded
        out["max_input_chars"] = family.max_input_chars
    if family.languages:
        out["languages"] = list(family.languages)
    out["max_input_seconds"] = family.max_input_seconds
    if family.task == "separation":
        out["stems"] = ["vocals", "instrumental"]
    if family.params:
        out["params"] = {
            key: {"type": p.type, "default": p.default, "min": p.min, "max": p.max}
            for key, p in family.params.items()
        }
    return out
