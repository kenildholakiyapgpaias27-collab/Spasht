"""Voice cloning: make accent-corrected speech sound like the original speaker.

How it works: tts.py renders the words in a clean US/UK accent with a stock voice;
Chatterbox voice conversion then re-renders that audio with the speaker's timbre,
taken from a short reference clip. The accent comes from the stock render, the voice from the user.

Heavy imports (torch, chatterbox) happen on first use so the app can start serving immediately.
"""
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

REPO = "ResembleAI/chatterbox"
_lock = threading.Lock()  # background warm-up and a first click must not load the model twice


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def _hf_file(name: str) -> str:
    """Use the cached file without a network round-trip; download only if it's missing."""
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(REPO, name, local_files_only=True)
    except Exception:
        return hf_hub_download(REPO, name)


@lru_cache(maxsize=1)
def _vc_cached():
    from chatterbox.vc import ChatterboxVC
    for f in ("s3gen.safetensors", "conds.pt"):
        path = _hf_file(f)
    return ChatterboxVC.from_local(Path(path).parent, _device())


@lru_cache(maxsize=1)
def _ve_cached():
    from chatterbox.models.voice_encoder import VoiceEncoder
    from safetensors.torch import load_file
    ve = VoiceEncoder()
    ve.load_state_dict(load_file(_hf_file("ve.safetensors")))
    return ve.to("cpu").eval()


def _vc():
    with _lock:
        return _vc_cached()


def _ve():
    with _lock:
        return _ve_cached()


def clone(source_wav: str, reference_wav: str) -> str:
    """Re-voice `source_wav` (stock accent render) with the speaker in `reference_wav`."""
    import torchaudio as ta
    vc = _vc()
    wav = vc.generate(source_wav, target_voice_path=reference_wav)
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    ta.save(out, wav.cpu(), vc.sr)
    return out


def _embed(path: str):
    import librosa
    wav, _ = librosa.load(path, sr=16000)
    return _ve().embeds_from_wavs([wav], sample_rate=16000)[0]


def voice_match(a: str, b: str) -> float:
    """Cosine similarity of speaker embeddings (0..1). Same speaker is typically > 0.75."""
    import numpy as np
    ea, eb = _embed(a), _embed(b)
    return float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb)))
