"""Speech-to-text. Two engines:

- "whisper": OpenAI Whisper running locally (faster-whisper / CTranslate2). Default; free; audio stays on this Mac.
- "wispr":   Wispr Flow cloud API (spasht/asr_wispr.py). Turned on with SPASHT_ASR=wispr + WISPR_API_KEY.
             If Wispr fails (no key, network, limit, server error), local Whisper is used instead.
"""
import logging
import threading
from functools import lru_cache

from spasht import config, textnorm

_lock = threading.Lock()
log = logging.getLogger("spasht.asr")


@lru_cache(maxsize=4)
def _load(name: str):
    from faster_whisper import WhisperModel
    kw = dict(device=config.WHISPER_DEVICE, compute_type=config.WHISPER_COMPUTE)
    try:  # cached copy, no network round-trip
        return WhisperModel(name, local_files_only=True, **kw)
    except Exception:  # first use of this model: download it
        return WhisperModel(name, **kw)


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
