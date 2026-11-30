"""Speech-to-text. Two engines:

- "whisper": OpenAI Whisper running locally (faster-whisper / CTranslate2). Default; free; audio stays on this computer.
- "wispr":   Wispr Flow cloud API (spasht/asr_wispr.py). Turned on with SPASHT_ASR=wispr + WISPR_API_KEY.
             If Wispr fails (no key, network, limit, server error), local Whisper is used instead.
"""
import logging
import threading
from functools import lru_cache

from spasht import config, models, textnorm

_lock = threading.Lock()
log = logging.getLogger("spasht.asr")


@lru_cache(maxsize=4)
def _load(name: str):
    # PyTorch must load before Whisper's engine (CTranslate2). On Windows both include a file named
    # cudnn64_9.dll; if CTranslate2's copy loads first, the app crashes when PyTorch uses an NVIDIA GPU.
    import torch  # noqa: F401
    from faster_whisper import WhisperModel, download_model
    revision = models.WHISPER_REVISIONS.get(name)
    try:  # cached copy, no network round-trip
        path = download_model(name, local_files_only=True, revision=revision)
    except Exception:  # first use of this model: download it
        path = download_model(name, revision=revision)
    try:
        return WhisperModel(path, device=config.WHISPER_DEVICE, compute_type=config.WHISPER_COMPUTE)
    except (RuntimeError, ValueError) as e:  # this build has no support for that device or precision
        if config.WHISPER_DEVICE == "cpu" and config.WHISPER_COMPUTE == "int8":
            raise
        log.warning("Whisper can't use %s/%s (%s). Using the CPU.", config.WHISPER_DEVICE, config.WHISPER_COMPUTE, e)
        return WhisperModel(path, device="cpu", compute_type="int8")


def _model(name: str | None = None):
    with _lock:
        return _load(name or config.WHISPER_MODEL)


def load(name: str | None = None) -> None:
    """Warm the model (downloads on first use)."""
    _model(name)


def transcribe(audio_path: str, glossary: str = "", model: str | None = None, engine: str | None = None) -> str:
    """Audio file -> English text. `glossary`: comma-separated names/terms to get right.

    engine=None uses config.ASR_ENGINE; pass engine="whisper" to force local Whisper (e.g. internal checks).
    """
    return transcribe_ex(audio_path, glossary, model, engine)[0]


def transcribe_ex(audio_path: str, glossary: str = "", model: str | None = None,
                  engine: str | None = None) -> tuple[str, str, str | None]:
    """Like transcribe(), but returns (text, engine_used, note). note explains a fallback, else None."""
    engine = (engine or config.ASR_ENGINE).lower()
    if engine == "wispr":
        from spasht import asr_wispr
        try:
            return textnorm.tidy(asr_wispr.transcribe(audio_path, glossary)), "wispr", None
        except Exception as e:  # never fail a conversion because the cloud call failed
            note = f"Wispr Flow unavailable ({e}). Used local Whisper instead."
            log.warning(note)
            return _whisper(audio_path, glossary, model), "whisper", note
    return _whisper(audio_path, glossary, model), "whisper", None


def _whisper(audio_path: str, glossary: str = "", model: str | None = None) -> str:
    terms = ", ".join(t.strip() for t in glossary.split(",") if t.strip())
    segments, _info = _model(model).transcribe(
        audio_path,
        language="en",
        beam_size=config.WHISPER_BEAM,
        vad_filter=True,
        condition_on_previous_text=False,  # avoids hallucinated repeats on short clips
        initial_prompt=f"Glossary: {terms}." if terms else None,
        hotwords=terms or None,
    )
    return textnorm.tidy(" ".join(s.text.strip() for s in segments))
