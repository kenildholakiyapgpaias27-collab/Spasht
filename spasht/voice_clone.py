"""Voice cloning: make accent-corrected speech sound like the original speaker.

How it works: tts.py renders the words in the chosen accent with a stock voice; Chatterbox voice
conversion then re-renders that audio with the speaker's timbre, taken from a short reference clip.
The accent comes from the stock render, the voice from the user.

`prepare_voice` analyses the speaker once; the result is reused for every accent.
Heavy imports (torch, chatterbox) happen on first use so the app can start serving immediately.
"""
import logging
import threading
from functools import lru_cache

from spasht import config, models, workspace

_lock = threading.Lock()        # background warm-up and a first click must not load the model twice
# The model keeps the current speaker in shared state, so only one conversion may use it at a time.
# The accent engine shares this lock: both models compete for the same GPU memory.
infer_lock = threading.RLock()
log = logging.getLogger("spasht.voice")


@lru_cache(maxsize=1)
def _device() -> str:
    """Best available device on this computer: NVIDIA GPU, Apple GPU, or CPU. Override with SPASHT_DEVICE."""
    import torch
    available = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if config.DEVICE != "auto":
        if available.get(config.DEVICE):
            return config.DEVICE
        log.warning("SPASHT_DEVICE=%s is not available here; choosing automatically.", config.DEVICE)
    return next(d for d in ("cuda", "mps", "cpu") if available[d])


@lru_cache(maxsize=1)
def _vc_cached():
    from chatterbox.vc import ChatterboxVC
    folder = models.fetch_dir(models.CHATTERBOX, ("s3gen.safetensors", "conds.pt"))
    try:
        return ChatterboxVC.from_local(folder, _device())
    except RuntimeError as e:  # e.g. the GPU is full or its driver is broken
        if _device() == "cpu":
            raise
        log.warning("Voice model could not load on %s (%s). Using the CPU, which is slower.", _device(), e)
        return ChatterboxVC.from_local(folder, "cpu")


@lru_cache(maxsize=1)
def _ve_cached():
    from chatterbox.models.voice_encoder import VoiceEncoder
    from safetensors.torch import load_file
    ve = VoiceEncoder()
    ve.load_state_dict(load_file(models.fetch_dir(models.CHATTERBOX, ("ve.safetensors",)) / "ve.safetensors"))
    return ve.to("cpu").eval()


def _vc():
    with _lock:
        return _vc_cached()


def _ve():
    with _lock:
        return _ve_cached()


def prepare_voice(reference_wav: str) -> dict:
    """Analyse a speaker once. Pass the result to `clone` for as many clips as needed."""
    vc = _vc()
    with infer_lock:
        vc.set_target_voice(reference_wav)
        return vc.ref_dict


def clone(source_wav: str, voice: "dict | str", steps: "int | None" = None) -> str:
    """Re-voice `source_wav` (stock accent render) as `voice`: a prepared voice, or a path to a clip.
    `steps` overrides config.VC_STEPS (live mode uses fewer steps: much faster, slightly less like you)."""
    import librosa
    import torch
    if isinstance(voice, str):
        voice = prepare_voice(voice)
    vc = _vc()
    audio, _ = librosa.load(source_wav, sr=16000)
    with infer_lock, torch.inference_mode():
        tokens, _ = vc.s3gen.tokenizer(torch.from_numpy(audio).float().to(vc.device)[None, ])
        wav, _ = vc.s3gen.inference(speech_tokens=tokens, ref_dict=dict(voice), n_cfm_timesteps=steps or config.VC_STEPS)
        wav = wav.squeeze(0).detach().cpu().numpy()
    # Same inaudible "AI-generated" watermark that Chatterbox's own generate() adds.
    return workspace.write_wav(vc.watermarker.apply_watermark(wav, sample_rate=vc.sr), vc.sr)


def _embed(path: str):
    import librosa
    wav, _ = librosa.load(path, sr=16000)
    return _ve().embeds_from_wavs([wav], sample_rate=16000)[0]


def voice_match(a: str, b: str) -> float:
    """Cosine similarity of speaker embeddings (0..1). Same speaker is typically > 0.75."""
    import numpy as np
    ea, eb = _embed(a), _embed(b)
    return float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb)))
