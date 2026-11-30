"""Accent render: speak the transcript in the chosen accent.

- system accents: a native macOS English voice (`say`)
- reference accents: Chatterbox text-to-speech, copying the accent of a real-speaker clip

This sets the accent and rhythm only; voice_clone.py then swaps in the speaker's own voice.
"""
import os
import re
import subprocess
import tempfile
import threading
from functools import lru_cache

from spasht import accents

_lock = threading.Lock()


def synthesize(text: str, accent: str = "us", gender: str = "Male", rate_wpm: int = 175,
               custom_clip: str | None = None) -> str:
    a = accents.get(accent)
    if a.engine == "system":
        return _say(text, accents.system_voice(a, gender), rate_wpm)
    clip = custom_clip if a.id == accents.CUSTOM else a.clip
    if not reference_ready():
        raise RuntimeError(f"The {a.name} accent needs the accent engine, which isn't installed yet "
                           "(first-time download). Studio accents work now.")
    if not clip:
        raise ValueError("Upload a custom accent clip first.")
    return _reference(text, clip)


# ---------- macOS voices ----------

def _say(text: str, voice: str, rate_wpm: int) -> str:
    # Render to AIFF, then convert: `say` writing WAV at a custom rate can clip the sentence start.
    aiff = tempfile.NamedTemporaryFile(suffix=".aiff", delete=False).name
    subprocess.run(["say", "-v", voice, "-r", str(rate_wpm), "-o", aiff, text], check=True)
    out = aiff[:-5] + ".wav"
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", aiff, out], check=True)
    os.remove(aiff)
    return out


# ---------- Chatterbox reference-accent TTS ----------
# Two interchangeable engines; Turbo is used when its weights are on disk because it is far
# faster on Apple Silicon (no classifier-free guidance, one-step audio decoder).

TURBO_REPO, STANDARD_REPO = "ResembleAI/chatterbox-turbo", "ResembleAI/chatterbox"
TURBO_FILES = ("t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors", "ve.safetensors", "conds.pt",
               "vocab.json", "merges.txt", "tokenizer_config.json")
STANDARD_FILES = ("ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt")


def _cached_dir(repo: str, files: tuple[str, ...]):
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    try:
        paths = [hf_hub_download(repo, f, local_files_only=True) for f in files]
        return Path(paths[0]).parent
    except Exception:
        return None


def engine_name() -> str | None:
    if _cached_dir(TURBO_REPO, TURBO_FILES):
        return "turbo"
    if _cached_dir(STANDARD_REPO, STANDARD_FILES):
        return "standard"
    return None


@lru_cache(maxsize=2)
def _tts_cached(name: str):
    from spasht.voice_clone import _device
    if name == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        return ChatterboxTurboTTS.from_local(_cached_dir(TURBO_REPO, TURBO_FILES), _device())
    from chatterbox.tts import ChatterboxTTS
    return ChatterboxTTS.from_local(_cached_dir(STANDARD_REPO, STANDARD_FILES), _device())


def _tts(name: str | None = None):
    name = name or engine_name()
    if name is None:
        raise RuntimeError("Accent engine not installed.")
    with _lock:
        return name, _tts_cached(name)


def load_reference_engine() -> None:
    _tts()


def reference_ready() -> bool:
    """True once an accent engine's weights are on disk (first-time download of 2-3 GB)."""
    return engine_name() is not None


def _sentences(text: str, max_chars: int = 220) -> list[str]:
    """Chatterbox is most stable on one sentence at a time."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    out = []
    for p in parts:
        while len(p) > max_chars:  # very long sentence: split at a comma near the limit
            cut = p.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            out.append(p[:cut + 1].strip()); p = p[cut + 1:].strip()
        if p:
            out.append(p)
    return out or [text]


def _reference(text: str, clip: str, engine: str | None = None) -> str:
    import torch
    import torchaudio as ta
    name, model = _tts(engine)
    gap = torch.zeros(1, int(0.18 * model.sr))
    pieces = []
    for s in _sentences(text):
        if name == "turbo":
            wav = model.generate(s, audio_prompt_path=clip, temperature=0.7)
        else:
            # cfg_weight > 0 keeps the reference speaker's accent (Chatterbox inherits accent from the prompt).
            wav = model.generate(s, audio_prompt_path=clip, exaggeration=0.5, cfg_weight=0.5, temperature=0.7)
        pieces += [wav.cpu(), gap]
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    ta.save(out, torch.cat(pieces[:-1], dim=1), model.sr)
    return out
