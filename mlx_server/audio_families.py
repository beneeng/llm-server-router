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
    type: str  # "number" | "integer" | "boolean" | "enum"
    default: object
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class MusicTask:
    """One `task` of POST /v1/audio/music and what its request takes."""

    audio: str | None = None  # the `file` upload: None | "optional" | "required"
    lyrics: str = "optional"  # "optional" | "required"
    duration: tuple[int, int] | None = None  # range of `duration` in seconds
    score: bool = False  # takes an ABC `score`, which can replace `file`
    tracks: tuple[str, ...] = ()  # instruments `tracks` may name
    params: dict[str, Param] = field(default_factory=dict)
    # The result lies on the sample grid of `file`, to be mixed with it.
    aligned: bool = False


@dataclass(frozen=True)
class Family:
    task: str  # "speech" | "transcription" | "separation" | "conversion" | "music" | "edit"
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
    # Limit of the second input of a voice conversion, the voice sample.
    max_reference_seconds: int | None = None
    # Music: the tasks, and limits of the style `prompt` and the `lyrics`.
    music: dict[str, MusicTask] = field(default_factory=dict)
    max_prompt_chars: int | None = None
    max_lyrics_chars: int | None = None
    min_input_seconds: int | None = None
    # Arguments every request passes to the model unchanged (a limit that is
    # not the client's to choose).
    fixed_args: dict = field(default_factory=dict)
    # Serves POST /v1/audio/scores too: the melody of a recording as ABC notation.
    scores: bool = False


def _number(default: float, low: float, high: float) -> Param:
    return Param("number", default, low, high)


def _integer(default: int, low: int, high: int) -> Param:
    return Param("integer", default, low, high)


def _boolean(default: bool) -> Param:
    return Param("boolean", default)


_QWEN_LANGUAGES = {
    "de": "german", "en": "english", "fr": "french", "es": "spanish", "it": "italian",
    "pt": "portuguese", "ru": "russian", "ja": "japanese", "ko": "korean", "zh": "chinese",
}

_CHATTERBOX_LANGUAGES = (
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms",
    "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
)

_ACE_LANGUAGES = (
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he",
    "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
    "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr",
    "uk", "ur", "vi", "yue", "zh",
)
ACE_TRACKS = (
    "vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "percussion",
    "strings", "synth", "brass", "woodwinds", "fx",
)


def _ace_step(*, complete: bool) -> Family:
    tasks = {
        "generate": MusicTask(duration=(10, 600)),
        "cover": MusicTask(
            audio="required",
            # Share of the steps that follow the source; 1 stays close to it,
            # lower values leave more room for the new style.
            params={"audio_cover_strength": _number(0.4, 0.0, 1.0)},
        ),
    }
    if complete:
        # Builds instruments around a recording; only the base model can.
        tasks["complete"] = MusicTask(audio="required", tracks=ACE_TRACKS, aligned=True)
    return Family(
        task="music",
        music=tasks,
        params={
            "steps": _integer(50, 8, 100),
            "guidance": _number(7.0, 1.0, 15.0),
            "shift": _number(3.0, 1.0, 5.0),
        },
        languages=_ACE_LANGUAGES,
        seeded=True,
        min_input_seconds=6,
        max_input_seconds=600,
        max_prompt_chars=512,  # the model silently truncates beyond
        max_lyrics_chars=4096,
    )


FAMILIES: dict[str, Family] = {
    "ace-step": _ace_step(complete=False),
    "ace-step-base": _ace_step(complete=True),
    # Sings a song anew from its score: a cover keeps the melody, not the sound.
    "yue2": Family(
        task="music",
        music={
            "generate": MusicTask(
                params={"cot": Param("enum", "full", choices=("off", "melody", "full"))}),
            "cover": MusicTask(
                audio="optional", score=True, lyrics="required",
                # What the score fixes: the melody, or the chords too.
                params={"cot": Param("enum", "melody", choices=("melody", "full"))},
            ),
        },
        params={"steps": _integer(32, 8, 64)},
        seeded=True,
        scores=True,
        max_input_seconds=360,
        max_prompt_chars=1000,
        max_lyrics_chars=4096,
    ),
    # Changes words, or follows another instruction, keeping the voice.
    "auk": Family(
        task="edit",
        params={
            # Which wording the model was trained on for a change of words.
            "mode": Param("enum", "singing", choices=("singing", "speech")),
            "steps": _integer(32, 8, 64),
            "guidance": _number(2.0, 0.0, 5.0),
        },
        seeded=True,
        max_input_seconds=15,  # input and output share the model's 30 s
    ),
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
            # The engine's own default; 2.0 made German sentences run on into babble.
            "repetition_penalty": _number(1.2, 1.0, 3.0),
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
    # Boson's license: own content is fine with credit "Higgs Audio" by Boson AI;
    # no product or service built on it (documented only).
    # Control tokens such as <|emotion:fear|> are part of `input` and go through.
    "higgs-tts-3": Family(
        task="speech",
        params={
            "temperature": _number(0.8, 0.1, 1.5),
            "top_k": _integer(50, 1, 100),
        },
        fixed_args={"max_new_tokens": 2048},
        voice_cloning="optional",
        ref_text=True,
        seeded=True,
        max_input_seconds=60,
        max_input_chars=800,
    ),
    "whisper": Family(task="transcription", max_input_seconds=3600),
    "mel-roformer": Family(task="separation", max_input_seconds=600),
    # Singing voice conversion (pitch conditioned); speech works too.
    "seed-vc": Family(
        task="conversion",
        params={
            "steps": _integer(30, 4, 100),
            "cfg_rate": _number(0.7, 0.0, 1.0),
            "semitone_shift": _integer(0, -24, 24),
            # Move the pitch to the range of the reference voice. Good for
            # speech, usually wrong for singing.
            "auto_pitch": _boolean(False),
        },
        seeded=True,
        max_input_seconds=600,
        max_reference_seconds=25,  # the model never looks further
    ),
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
    if family.task in ("conversion", "edit"):
        out["seed"] = family.seeded
    if family.task == "conversion":
        out["max_reference_seconds"] = family.max_reference_seconds
    if family.task == "music":
        out["seed"] = family.seeded
        out["scores"] = family.scores
        out["max_prompt_chars"] = family.max_prompt_chars
        out["max_lyrics_chars"] = family.max_lyrics_chars
        out["tasks"] = {name: _describe_task(t) for name, t in family.music.items()}
    if family.min_input_seconds:
        out["min_input_seconds"] = family.min_input_seconds
    if family.params:
        out["params"] = {key: _describe_param(p) for key, p in family.params.items()}
    return out


def _describe_task(task: MusicTask) -> dict:
    out: dict = {"audio": task.audio, "lyrics": task.lyrics, "score": task.score}
    if task.duration:
        out["duration"] = {"min": task.duration[0], "max": task.duration[1]}
    if task.tracks:
        out["tracks"] = list(task.tracks)
    if task.params:
        out["params"] = {key: _describe_param(p) for key, p in task.params.items()}
    return out


def _describe_param(param: Param) -> dict:
    out: dict = {"type": param.type, "default": param.default}
    if param.min is not None:
        out |= {"min": param.min, "max": param.max}
    if param.choices:
        out["choices"] = list(param.choices)
    return out
