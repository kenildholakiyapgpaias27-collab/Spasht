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


TOKENS_PER_SECOND = 25  # speech tokens; the matching mel spectrogram has two frames per token
FAST_FILE = "s3gen_meanflow.safetensors"


def _build(device: str):
    from chatterbox.vc import ChatterboxVC
    if config.VC_DECODER != "fast":
        return ChatterboxVC.from_local(models.fetch_dir(models.CHATTERBOX, ("s3gen.safetensors", "conds.pt")), device)
    from chatterbox.models.s3gen import S3Gen
    from safetensors.torch import load_file
    s3gen = S3Gen(meanflow=True)
    s3gen.load_state_dict(load_file(models.fetch_dir(models.TURBO, (FAST_FILE,)) / FAST_FILE), strict=True)
    return ChatterboxVC(s3gen.to(device).eval(), device)


@lru_cache(maxsize=1)
def _vc_cached():
    try:
        return _build(_device())
    except RuntimeError as e:  # e.g. the GPU is full or its driver is broken
        if _device() == "cpu" or isinstance(e, models.ModelUnavailable):
            raise
        log.warning("Voice model could not load on %s (%s). Using the CPU, which is slower.", _device(), e)
        return _build("cpu")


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


def release_gpu_cache() -> None:
    """Give memory PyTorch has finished with back to the GPU. Whisper shares the GPU but can't use memory that
    PyTorch keeps in reserve, and on Windows running out means slow system memory instead of an error."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload() -> None:
    """Free the voice model, so it is loaded again with the current settings. Used by the benchmarks.
    Voices prepared before this must be prepared again."""
    import gc
    with infer_lock, _lock:
        _vc_cached.cache_clear()
        gc.collect()
        release_gpu_cache()


def prepare_voice(reference_wav: str) -> dict:
    """Analyse a speaker once. Pass the result to `clone` for as many clips as needed."""
    import torch
    vc = _vc()
    # Chatterbox analyses voices with training left on. Without no_grad, every result keeps about 290 MB of
    # intermediate values on the GPU for as long as the voice is in use.
    with infer_lock, torch.no_grad():
        vc.set_target_voice(reference_wav)
        voice, vc.ref_dict = vc.ref_dict, None  # don't keep someone's voice in the shared model
    return _shorten_example(voice, config.VC_EXAMPLE_SECONDS)


def _shorten_example(voice: dict, seconds: float) -> dict:
    """Keep only the start of the example the decoder continues from. The voice fingerprint is left whole."""
    import torch
    keep = max(TOKENS_PER_SECOND, int(seconds * TOKENS_PER_SECOND))
    if voice["prompt_token"].shape[1] <= keep:
        return voice
    return {**voice,
            "prompt_token": voice["prompt_token"][:, :keep],
            "prompt_token_len": torch.full_like(voice["prompt_token_len"], keep),
            "prompt_feat": voice["prompt_feat"][:, :2 * keep]}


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
        wav, _ = vc.s3gen.inference(speech_tokens=tokens, ref_dict=dict(voice),
                                     n_cfm_timesteps=steps or config.VC_STEPS or None)  # None: decoder's default
        wav = wav.squeeze(0).detach().cpu().numpy()
        release_gpu_cache()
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
