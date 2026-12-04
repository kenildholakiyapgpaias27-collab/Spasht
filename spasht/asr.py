"""Speech-to-text. Two engines:

- "whisper": OpenAI Whisper running locally (faster-whisper / CTranslate2). Default; free; audio stays on this computer.
- "wispr":   Wispr Flow cloud API (spasht/asr_wispr.py). Turned on with SPASHT_ASR=wispr + WISPR_API_KEY.
             If Wispr fails (no key, network, limit, server error), local Whisper is used instead.
"""
import logging
import sys
import threading
from dataclasses import dataclass, field
from functools import lru_cache

from spasht import config, models, textnorm

_lock = threading.Lock()
log = logging.getLogger("spasht.asr")


GPU_MODEL, CPU_MODEL = "large-v3-turbo", "small.en"  # what "auto" picks
MIN_GPU_BYTES = 3.5e9  # Whisper shares the GPU with the voice model; smaller GPUs would run out of memory


def _device_and_precision() -> tuple[str, str]:
    """Where Whisper should run on this computer, and how precisely."""
    device, compute = config.WHISPER_DEVICE, config.WHISPER_COMPUTE
    if device == "auto":
        import torch
        use_gpu = (sys.platform == "win32" and config.DEVICE in ("auto", "cuda") and torch.cuda.is_available()
                   and torch.cuda.get_device_properties(0).total_memory >= MIN_GPU_BYTES)
        device = "cuda" if use_gpu else "cpu"
    if compute == "auto":
        compute = {"cuda": "int8_float16", "mps": "float16"}.get(device, "int8")
    return device, compute


def _check(model) -> None:
    """Transcribe a moment of silence. A missing GPU library only shows up on first use, not while loading."""
    import numpy as np
    segments, _info = model.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)
    list(segments)


def _download(name: str) -> str:
    from faster_whisper import download_model
    revision = models.WHISPER_REVISIONS.get(name)
    try:  # cached copy, no network round-trip
        return download_model(name, local_files_only=True, revision=revision)
    except Exception:  # first use of this model: download it
        return download_model(name, revision=revision)


@lru_cache(maxsize=2)
def _load(name: str):
    # PyTorch must load before Whisper's engine (CTranslate2). On Windows both include a file named
    # cudnn64_9.dll; if CTranslate2's copy loads first, the app crashes when PyTorch uses an NVIDIA GPU.
    import torch  # noqa: F401
    from faster_whisper import WhisperModel
    device, compute = _device_and_precision()
    chosen = name if name != "auto" else (GPU_MODEL if device == "cuda" else CPU_MODEL)
    path = _download(chosen)
    try:
        model = WhisperModel(path, device=device, compute_type=compute)
        _check(model)
        return model
    except (RuntimeError, ValueError) as e:  # not supported here, or not enough GPU memory
        if (device, compute) == ("cpu", "int8"):
            raise
        log.warning("Whisper can't use %s/%s (%s). Using the CPU.", device, compute, e)
        return WhisperModel(_download(CPU_MODEL) if name == "auto" else path, device="cpu", compute_type="int8")


def _model(name: str | None = None):
    with _lock:
        return _load(name or config.WHISPER_MODEL)


def load(name: str | None = None) -> None:
    """Warm the model (downloads on first use)."""
    _model(name)


def transcribe(audio_path: str, glossary: str = "", model: str | None = None, engine: str | None = None,
               live: bool = False) -> str:
    """Audio file -> English text. `glossary`: comma-separated names/terms to get right.

    engine=None uses config.ASR_ENGINE; pass engine="whisper" to force local Whisper (e.g. internal checks).
    live=True is for short phrases in live mode: faster, and returns "" if nobody is speaking.
    """
    return transcribe_ex(audio_path, glossary, model, engine, live)[0]


def transcribe_ex(audio_path: str, glossary: str = "", model: str | None = None,
                  engine: str | None = None, live: bool = False) -> tuple[str, str, str | None]:
    """Like transcribe(), but returns (text, engine_used, note). note explains a fallback, else None."""
    engine = (engine or config.ASR_ENGINE).lower()
    if engine == "wispr":
        from spasht import asr_wispr
        try:
            return textnorm.tidy(asr_wispr.transcribe(audio_path, glossary)), "wispr", None
        except Exception as e:  # never fail a conversion because the cloud call failed
            note = f"Wispr Flow unavailable ({e}). Used local Whisper instead."
            log.warning(note)
            return (_whisper_live if live else _whisper)(audio_path, glossary, model), "whisper", note
    return (_whisper_live if live else _whisper)(audio_path, glossary, model), "whisper", None


def _whisper(audio_path: str, glossary: str = "", model: str | None = None) -> str:
    return textnorm.tidy(" ".join(s.text.strip() for s in _segments(audio_path, glossary, model)))


def _segments(audio_path: str, glossary: str = "", model: str | None = None, word_times: bool = False) -> list:
    terms = ", ".join(t.strip() for t in glossary.split(",") if t.strip())
    segments, _info = _model(model).transcribe(
        audio_path,
        language="en",
        beam_size=config.WHISPER_BEAM,
        vad_filter=True,
        condition_on_previous_text=False,  # avoids hallucinated repeats on short clips
        initial_prompt=f"Glossary: {terms}." if terms else None,
        hotwords=terms or None,
        word_timestamps=word_times,
    )
    return list(segments)


@dataclass
class Heard:
    text: str
    engine: str                        # "whisper" | "wispr"
    note: "str | None"                 # why a fallback happened, if it did
    words: list = field(default_factory=list)  # timing.Word for each word; empty if the engine gives no times


def transcribe_timed(audio_path: str, glossary: str = "", model: str | None = None) -> Heard:
    """Like transcribe_ex(), and also when each word was said, so the result can keep the speaker's timing."""
    from spasht import timing
    if config.ASR_ENGINE == "wispr":  # Wispr Flow gives text only; timing.spread() shares the time out instead
        text, engine, note = transcribe_ex(audio_path, glossary, model)
        if engine == "wispr":
            return Heard(text, engine, note)
        note_on_fallback = note
    else:
        note_on_fallback = None
    segments = _segments(audio_path, glossary, model, word_times=True)
    words = [timing.Word(w.word, w.start, w.end) for s in segments for w in (s.words or [])]
    text = textnorm.tidy(" ".join(s.text.strip() for s in segments))
    return Heard(text, "whisper", note_on_fallback, words)


def _whisper_live(audio_path: str, glossary: str = "", model: str | None = None) -> str:
    """Whisper for one short phrase. It's tuned for speed, so it first checks that someone is speaking: given
    only noise, Whisper can make up words, and a meeting would hear them."""
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    samples = decode_audio(audio_path, sampling_rate=16000)
    if not get_speech_timestamps(samples, VadOptions(min_speech_duration_ms=150)):
        return ""
    segments, _info = _model(model or config.LIVE_WHISPER_MODEL).transcribe(
        samples,
        language="en",
        beam_size=config.LIVE_WHISPER_BEAM,
        vad_filter=False,            # already checked above
        without_timestamps=True,
        temperature=0.0,             # no slow retries
        condition_on_previous_text=False,
        hotwords=glossary or None,
    )
    kept = [s.text.strip() for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -0.8)]
    return textnorm.tidy(" ".join(kept))
