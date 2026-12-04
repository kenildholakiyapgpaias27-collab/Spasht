"""Accent render: speak the transcript in the chosen accent.

- quick accents:     Piper voices, identical on Windows, macOS and Linux
                     (macOS can use its built-in voices instead: SPASHT_QUICK_ENGINE=say)
- reference accents: Chatterbox text-to-speech, copying the accent of a real-speaker clip

This sets the accent and rhythm only; voice_clone.py then swaps in the speaker's own voice.
"""
import logging
import re
import subprocess
import sys
import threading
from collections import OrderedDict
from functools import lru_cache

from spasht import accents, config, models, voice_clone, workspace

_lock = threading.Lock()
log = logging.getLogger("spasht.tts")


def synthesize(text: str, accent: str = "us", gender: str = "Male", rate_wpm: int = 175,
               custom_clip: str | None = None) -> str:
    """Text -> path of a WAV spoken in `accent`. `gender` picks the stock voice; matching the speaker's
    own pitch gives voice conversion less to change."""
    text = " ".join(text.split())
    if not text:
        raise ValueError("There is no text to speak.")
    a = accents.get(accent)
    if a.engine == "system":
        if use_macos_voices():
            return _say(text, accents.system_voice(a, gender), rate_wpm)
        return _piper(text, accents.piper_voice(a, gender), rate_wpm)
    clip = custom_clip if a.id == accents.CUSTOM else a.clip
    if not clip:
        raise ValueError("Upload a custom accent clip first.")
    return _reference(text, clip)


def synthesize_timed(plan: "list", seconds: float, accent: str = "us", gender: str = "Male",
                     custom_clip: str | None = None) -> "tuple[str, list]":
    """Say each timing.Phrase when the speaker said it, at a pace that fits, on a timeline `seconds` long.
    Returns (path of the WAV, spans of the spoken phrases) for timing.finish() after voice conversion."""
    import numpy as np

    from spasht import timing
    if not plan:
        raise ValueError("There is no text to speak.")
    a = accents.get(accent)
    if a.engine == "system":
        if use_macos_voices():
            voice = accents.system_voice(a, gender)

            def speak(text, pace):
                path = _say(text, voice, int(BASE_WPM * pace))
                try:
                    return _read(path)
                finally:
                    workspace.remove(path)
        else:
            voice = accents.piper_voice(a, gender)
            speak = lambda text, pace: _piper_samples(text, voice, BASE_WPM * pace)  # noqa: E731
        samples, sr, spans = timing.render(plan, seconds, speak)
    else:
        clip = custom_clip if a.id == accents.CUSTOM else a.clip
        if not clip:
            raise ValueError("Upload a custom accent clip first.")
        name, model = _tts()
        with voice_clone.infer_lock:  # these voices have no speed setting, so only the audio is stretched
            _use_clip(name, model, clip)
            samples, sr, spans = timing.render(plan, seconds, lambda text, pace: _reference_samples(text, name, model),
                                               can_pace=False)
    return workspace.write_wav(np.asarray(samples), sr), spans


def _read(path: str):
    import soundfile as sf
    samples, sr = sf.read(path, dtype="float32", always_2d=False)
    return (samples.mean(axis=1) if samples.ndim > 1 else samples), sr


def use_macos_voices() -> bool:
    return config.QUICK_ENGINE == "say" and sys.platform == "darwin"


# ---------- Piper: quick accents on every OS ----------

BASE_WPM = 175  # the pace at which a Piper voice speaks naturally


@lru_cache(maxsize=1)
def _espeak_dir():
    """espeak-ng (inside Piper) ignores data paths longer than about 160 characters and then fails with
    "phontab: No such file". When the install path is that long, point it at a short link instead."""
    import shutil
    from pathlib import Path

    from piper.phonemize_espeak import ESPEAK_DATA_DIR
    if len(str(ESPEAK_DATA_DIR)) < 150:
        return ESPEAK_DATA_DIR
    short = Path.home() / ".spasht" / "espeak-ng-data"
    if not (short / "phontab").exists():
        short.parent.mkdir(parents=True, exist_ok=True)
        if short.is_symlink() or short.exists():
            short.unlink() if short.is_symlink() else shutil.rmtree(short)
        try:
            short.symlink_to(ESPEAK_DATA_DIR, target_is_directory=True)
        except OSError:  # Windows without symlink rights: copy instead (about 18 MB)
            shutil.copytree(ESPEAK_DATA_DIR, short)
    return short


@lru_cache(maxsize=4)
def _piper_cached(model: str):
    from piper import PiperVoice
    name = model.rsplit("/", 1)[-1]
    folder = models.fetch_dir(models.PIPER, (model, model + ".json"))
    return PiperVoice.load(folder / name, config_path=folder / f"{name}.json", espeak_data_dir=_espeak_dir())


def load_quick_engine(accent_ids: "list[str] | None" = None) -> None:
    """Load the Piper voices for these accents (default: all quick ones) so the first conversion is fast."""
    if use_macos_voices():
        return
    for a in accents.SYSTEM:
        if accent_ids is None or a.id in accent_ids:
            for v in a.piper:
                with _lock:
                    _piper_cached(v.model)


def _piper(text: str, voice: "accents.PiperVoiceId", rate_wpm: int) -> str:
    return workspace.write_wav(*_piper_samples(text, voice, rate_wpm))


def _piper_samples(text: str, voice: "accents.PiperVoiceId", rate_wpm: float):
    import numpy as np
    from piper import SynthesisConfig
    with _lock:
        engine = _piper_cached(voice.model)
    speaker = None
    if voice.speaker:  # look speakers up by name: their numbers could differ between model versions
        speaker = engine.config.speaker_id_map[voice.speaker]
    settings = SynthesisConfig(speaker_id=speaker, length_scale=BASE_WPM / max(80, min(rate_wpm, 320)))
    chunks = [c.audio_float_array for c in engine.synthesize(text, settings)]
    if not chunks:
        raise ValueError("There is nothing to say in that text.")
    sr = engine.config.sample_rate
    gap = np.zeros(int(0.15 * sr), dtype=np.float32)
    parts = [p for c in chunks for p in (c, gap)][:-1]
    return np.concatenate(parts), sr


# ---------- macOS voices (optional) ----------

def _say(text: str, voice: str, rate_wpm: int) -> str:
    # Render to AIFF, then convert: `say` writing WAV at a custom rate can clip the sentence start.
    # The text goes through stdin: as an argument, text starting with "-" would be read as an option.
    aiff, out = workspace.new_path(".aiff"), workspace.new_path()
    try:
        subprocess.run(["say", "-v", voice, "-r", str(int(rate_wpm)), "-o", aiff, "-f", "-"],
                       input=text.encode(), check=True, timeout=120)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", aiff, out], check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        workspace.remove(out)
        raise RuntimeError("The macOS voice failed. Set SPASHT_QUICK_ENGINE=piper to use the built-in engine.") from e
    finally:
        workspace.remove(aiff)
    return out


# ---------- Chatterbox reference-accent TTS ----------
# Two interchangeable engines. Turbo is the default because it is far faster (no classifier-free
# guidance, two-step audio decoder). The standard engine is used only if it alone is downloaded.

TURBO_FILES = ("t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors", "ve.safetensors", "conds.pt",
               "vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
STANDARD_FILES = ("ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt")
MAX_PREPARED_CLIPS = 8


def engine_name() -> str | None:
    """Which accent engine is already downloaded, if any."""
    if models.cached_dir(models.TURBO, TURBO_FILES):
        return "turbo"
    if models.cached_dir(models.CHATTERBOX, STANDARD_FILES):
        return "standard"
    return None


@lru_cache(maxsize=1)  # each engine needs 2-3 GB of memory
def _tts_cached(name: str):
    device = voice_clone._device()
    if name == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS as Engine
        folder = models.fetch_dir(models.TURBO, TURBO_FILES)
    else:
        from chatterbox.tts import ChatterboxTTS as Engine
        folder = models.fetch_dir(models.CHATTERBOX, STANDARD_FILES)
    try:
        if name == "turbo" and config.VC_DECODER == "fast":
            return _share_decoder(Engine, folder)
        return Engine.from_local(folder, device)
    except RuntimeError as e:  # most often: not enough GPU memory beside the voice model
        if device == "cpu":
            raise
        log.warning("Accent engine could not load on %s (%s). Using the CPU, which is slower.", device, e)
        import torch
        if device == "cuda":
            torch.cuda.empty_cache()
        return Engine.from_local(folder, "cpu")


def _share_decoder(engine, folder):
    """Load Turbo without its decoder: it's the same one voice conversion uses, and a second copy costs 1 GB.

    On an NVIDIA GPU the speech generator also runs in half precision, which saves another 1 GB. Without this,
    a 4 GB GPU overflows into much slower system memory. The decoder, which makes the sound, stays in full
    precision.
    """
    vc = voice_clone._vc()
    model = engine.from_local(folder, "cpu")
    model.s3gen = vc.s3gen
    if vc.device == "cuda":
        model.t3.half()
    model.t3.to(vc.device)
    model.ve.to(vc.device)
    model.conds = None  # the built-in example voice; every accent sets its own
    model.device = vc.device
    return model


def _tts(name: str | None = None):
    name = name or engine_name() or "turbo"
    with _lock:
        return name, _tts_cached(name)


def load_reference_engine() -> None:
    """Load the accent engine, downloading it on first use (about 3 GB)."""
    _tts()


def reference_ready() -> bool:
    """True once the accent engine is on disk. If not, the first conversion downloads it."""
    return engine_name() is not None


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Split at a comma if there is one late enough, otherwise between words. Never inside a word."""
    out = []
    while len(sentence) > max_chars:
        cut = sentence.rfind(",", 0, max_chars) + 1
        if cut <= 40:
            cut = sentence.rfind(" ", 0, max_chars)
        if cut <= 0:  # one enormous "word": break at the next space, if any
            cut = sentence.find(" ")
            if cut <= 0:
                break
        out.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    return out + [sentence] if sentence else out


def _sentences(text: str, max_chars: int = 220) -> list[str]:
    """Chatterbox is most stable on one sentence at a time."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    return [piece for p in parts for piece in _split_long(p, max_chars)] or [text]


_prepared: "OrderedDict[tuple, object]" = OrderedDict()  # (engine, clip) -> analysed accent clip


def _use_clip(name: str, model, clip: str) -> None:
    """Point the engine at an accent clip, analysing each clip only once."""
    import torch
    key = (name, id(model), clip)
    if key not in _prepared:
        with torch.no_grad():  # see voice_clone.prepare_voice: otherwise each clip keeps about 290 MB on the GPU
            model.prepare_conditionals(clip, exaggeration=0.0 if name == "turbo" else 0.5)
        model.conds.t3.to(dtype=next(model.t3.parameters()).dtype)  # match the generator's precision
        if clip not in {a.clip for a in accents.all_accents()}:
            return  # a user's own upload: don't keep it
        _prepared[key] = model.conds
        while len(_prepared) > MAX_PREPARED_CLIPS:
            _prepared.popitem(last=False)
    _prepared.move_to_end(key)
    model.conds = _prepared[key]


def _reference_samples(text: str, name: str, model):
    """One phrase in the accent the engine is set to. The caller holds infer_lock and has called _use_clip."""
    import torch
    gap = torch.zeros(1, int(0.18 * model.sr))
    pieces = []
    for s in _sentences(text):
        if name == "turbo":
            wav = model.generate(s, temperature=0.7)
        else:
            wav = model.generate(s, exaggeration=0.5, cfg_weight=0.5, temperature=0.7)
        pieces += [wav.cpu(), gap]
        voice_clone.release_gpu_cache()
    return torch.cat(pieces[:-1], dim=1).squeeze(0).numpy(), model.sr


def _reference(text: str, clip: str, engine: str | None = None) -> str:
    import torch
    name, model = _tts(engine)
    gap = torch.zeros(1, int(0.18 * model.sr))
    pieces = []
    with voice_clone.infer_lock:
        _use_clip(name, model, clip)
        for s in _sentences(text):
            if name == "turbo":
                wav = model.generate(s, temperature=0.7)
            else:
                # cfg_weight > 0 keeps the reference speaker's accent (Chatterbox inherits accent from the prompt).
                wav = model.generate(s, exaggeration=0.5, cfg_weight=0.5, temperature=0.7)
            pieces += [wav.cpu(), gap]
            voice_clone.release_gpu_cache()  # generation leaves many odd-sized blocks behind
    return workspace.write_wav(torch.cat(pieces[:-1], dim=1).numpy(), model.sr)
