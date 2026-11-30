"""Check and clean a recording before anything else uses it.

Uploads are untrusted: the file is decoded only as far as the length limit, and everything after this
step works on our own WAV copy instead of the original file.
"""
from dataclasses import dataclass

from spasht import config, workspace

SR = 24000             # the voice model's sample rate; Whisper resamples this to 16 kHz itself
MIN_SECONDS = 0.6
VOICE_SECONDS = 10.0   # the voice model ignores anything after 10 s
SILENCE_RMS = 1e-4
HIGH_VOICE_HZ = 165.0  # between typical low- and high-pitched speaking voices


class AudioError(ValueError):
    """The recording can't be used. The message is safe to show to the user."""


@dataclass
class Clean:
    path: str          # whole recording, for transcription
    voice_path: str    # up to 10 s of actual speech, for copying the voice
    seconds: float
    stock_voice: str   # "Male" | "Female": which stock voice is closer in pitch


def decode(path: str):
    """Any common audio file -> mono float samples at SR. PyAV bundles its own decoders, so no ffmpeg is needed."""
    import av
    import numpy as np
    limit = int(config.MAX_SECONDS * SR)
    blocks, total = [], 0
    try:
        with av.open(path, metadata_errors="ignore") as f:
            if not f.streams.audio:
                raise AudioError("That file has no audio in it.")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
            frames = f.decode(f.streams.audio[0])
            for frame in frames:
                for out in resampler.resample(frame):
                    block = out.to_ndarray().reshape(-1)
                    blocks.append(block)
                    total += block.size
                if total > limit:
                    raise AudioError(f"That recording is too long. The limit is {config.MAX_SECONDS / 60:g} minutes.")
            for out in resampler.resample(None):
                blocks.append(out.to_ndarray().reshape(-1))
    except AudioError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as e:
        raise AudioError("That file could not be read as audio. Try a WAV, MP3, M4A, OGG or WebM file.") from e
    samples = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
    return np.nan_to_num(samples.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def speech_only(samples, seconds: float = VOICE_SECONDS):
    """The first `seconds` of actual speech, with long pauses removed, so silence doesn't dilute the voice copy."""
    import librosa
    import numpy as np
    parts, total, want = [], 0, int(seconds * SR)
    pad = int(0.08 * SR)
    end_of_last = 0
    for start, end in librosa.effects.split(samples, top_db=35, frame_length=2048, hop_length=512):
        start, end = max(end_of_last, start - pad), min(len(samples), end + pad)
        parts.append(samples[start:end])
        end_of_last = end
        total += end - start
        if total >= want:
            break
    return np.concatenate(parts)[:want] if parts else samples[:want]


def pitch_hz(samples) -> "float | None":
    """Typical pitch of the speech, or None if it can't be measured."""
    import librosa
    import numpy as np
    y = librosa.resample(samples, orig_sr=SR, target_sr=16000)
    if len(y) < 2048:
        return None
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    loud = (rms > 0.4 * rms.max()) & (f0 > 70) & (f0 < 380)  # vowels: loud, and not at the search limits
    return float(np.median(f0[loud])) if loud.sum() >= 5 else None


def prepare(path: str) -> Clean:
    import numpy as np
    samples = decode(path)
    seconds = len(samples) / SR
    if seconds < MIN_SECONDS:
        raise AudioError("That recording is too short. Speak for at least a few seconds.")
    if float(np.sqrt(np.mean(samples ** 2))) < SILENCE_RMS:
        raise AudioError("That recording is silent. Check that the right microphone is selected.")
    peak = float(np.abs(samples).max())
    if peak < 0.5 or peak > 1.0:  # very quiet or clipping input hurts both transcription and voice copying
        samples = samples * (0.9 / peak)
    speech = speech_only(samples)
    hz = pitch_hz(speech)
    return Clean(workspace.write_wav(samples, SR), workspace.write_wav(speech, SR), seconds,
                 "Female" if hz and hz >= HIGH_VOICE_HZ else "Male")
