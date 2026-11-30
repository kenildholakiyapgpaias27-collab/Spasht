"""Speech-to-text. Two engines:

- "whisper": OpenAI Whisper running locally (faster-whisper / CTranslate2). Default; free; audio stays on this computer.
- "wispr":   Wispr Flow cloud API (spasht/asr_wispr.py). Turned on with SPASHT_ASR=wispr + WISPR_API_KEY.
             If Wispr fails (no key, network, limit, server error), local Whisper is used instead.
"""
import logging
import sys
import threading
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
