"""Keep the speaker's timing: each phrase is said when they said it, takes about as long, and the pauses stay.

Without this, the accent voice reads the whole transcript at its own pace with no pauses, so a 30-second
recording came back as about 20 seconds.

    words from Whisper -> phrases (split at pauses) -> each phrase spoken to fit its time -> placed on the
    recording's timeline -> voice conversion -> silence restored between phrases, length made exact
"""
import re
from dataclasses import dataclass

PAUSE = 0.45          # a gap this long between words starts a new phrase
SENTENCE_GAP = 0.15   # after a full stop, a gap this long is enough
MAX_PHRASE = 12.0     # longer stretches are split: at a comma or short gap after 9 s, or else at 12 s
MIN_WORDS = 3         # shorter phrases are joined to a neighbour: very short text sounds unnatural
JOIN_GAP = 1.2        # ...if the gap to that neighbour is shorter than this
SLOWEST, FASTEST = 0.6, 1.6   # how far the voice's own pace may change, as a share of normal speed
STRETCH = (0.75, 1.35)        # then the audio itself may be made this much slower or faster
SQUEEZE = 1.6                 # most a phrase is sped up so it doesn't run into the next one
FADE = 0.02


@dataclass(frozen=True)
class Phrase:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


def phrases(words: "list[Word]") -> "list[Phrase]":
    """Group timed words into phrases, split where the speaker paused."""
    groups: list[list[Word]] = []
    for w in words:
        if not w.text.strip():
            continue
        if groups:
            prev = groups[-1][-1]
            gap = w.start - prev.end
            length = w.end - groups[-1][0].start
            sentence_end = prev.text.rstrip().endswith((".", "!", "?"))
            natural_break = gap > 0.1 or prev.text.rstrip().endswith((",", ";", ":"))
            if (gap >= PAUSE or (sentence_end and gap >= SENTENCE_GAP)
                    or (length > 0.75 * MAX_PHRASE and natural_break) or length > MAX_PHRASE):
                groups.append([w])
                continue
        if groups:
            groups[-1].append(w)
        else:
            groups.append([w])

    # Join very short phrases to the closer neighbour, if it's close enough.
    i = 0
    while i < len(groups):
        g = groups[i]
        if len(g) < MIN_WORDS and len(groups) > 1:
            before = g[0].start - groups[i - 1][-1].end if i > 0 else float("inf")
            after = groups[i + 1][0].start - g[-1].end if i + 1 < len(groups) else float("inf")
            if min(before, after) < JOIN_GAP:
                if before <= after:
                    groups[i - 1].extend(g)
                else:
                    groups[i + 1][:0] = g
                del groups[i]
                i = max(0, i - 1)
                continue
        i += 1
    return [Phrase(_join(g), g[0].start, g[-1].end) for g in groups]


def _join(words: "list[Word]") -> str:
    from spasht import textnorm
    return textnorm.tidy("".join(w.text if w.text.startswith(" ") else " " + w.text for w in words))


def fit_to_speech(plan: "list[Phrase]", samples, sr: int) -> "list[Phrase]":
    """Whisper often starts a word during the silence before it. Trim each phrase to where there's sound, so the
    accent voice isn't slowed down to fill a pause."""
    import librosa
    parts = librosa.effects.split(samples, top_db=35, frame_length=1024, hop_length=256) / sr
    out = []
    for p in plan:
        inside = [(a, b) for a, b in parts if b > p.start - 0.1 and a < p.end + 0.1]
        if not inside:
            out.append(p)
            continue
        start, end = max(p.start, inside[0][0] - 0.05), min(p.end, inside[-1][1] + 0.05)
        out.append(Phrase(p.text, start, end) if end - start >= 0.3 else p)
    return out


def spread(text: str, start: float, end: float) -> "list[Phrase]":
    """No word times (e.g. Wispr Flow): give each sentence a share of the speaking time, by length."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]
    total = sum(len(s) for s in sentences)
    out, at = [], start
    for s in sentences:
        span = (end - start) * len(s) / total
        out.append(Phrase(s, at, at + span))
        at += span
    return out


def speech_bounds(samples, sr: int) -> "tuple[float, float]":
    """Where speech starts and ends in a recording, in seconds."""
    import librosa
    parts = librosa.effects.split(samples, top_db=35, frame_length=2048, hop_length=512)
    if not len(parts):
        return 0.0, len(samples) / sr
    return parts[0][0] / sr, parts[-1][1] / sr


def trim(samples, sr: int):
    """Remove the silence a voice leaves before and after a phrase."""
    import librosa
    import numpy as np
    if len(samples) == 0:
        return samples
    _, (a, b) = librosa.effects.trim(samples, top_db=40, frame_length=1024, hop_length=256)
    pad = int(0.03 * sr)
    return np.ascontiguousarray(samples[max(0, a - pad):min(len(samples), b + pad)])


def stretch(samples, sr: int, speed: float):
    """Make audio faster (speed > 1) or slower without changing its pitch."""
    import numpy as np
    if abs(speed - 1) < 0.01 or len(samples) < sr // 20:
        return samples
    try:
        return _atempo(samples, sr, speed)
    except Exception:  # an older PyAV without its audio filters: librosa is slower and sounds a little rougher
        import librosa
        return librosa.effects.time_stretch(np.asarray(samples, dtype=np.float32), rate=speed)


def _atempo(samples, sr: int, speed: float):
    """FFmpeg's atempo filter (inside PyAV), which keeps speech clear when changing its speed."""
    import av
    import numpy as np
    graph = av.filter.Graph()
    node = graph.add_abuffer(format="flt", sample_rate=sr, layout="mono")
    first = node
    left = speed
    while left > 2.0 or left < 0.5:  # one atempo step handles 0.5x to 2x
        step = 2.0 if left > 2.0 else 0.5
        nxt = graph.add("atempo", str(step))
        node.link_to(nxt)
        node, left = nxt, left / step
    nxt = graph.add("atempo", f"{left:.6f}")
    node.link_to(nxt)
    sink = graph.add("abuffersink")
    nxt.link_to(sink)
    graph.configure()
    frame = av.AudioFrame.from_ndarray(np.asarray(samples, dtype=np.float32)[None, :], format="flt", layout="mono")
    frame.sample_rate, frame.pts = sr, 0
    first.push(frame)
    first.push(None)
    out = []
    while True:
        try:
            out.append(sink.pull().to_ndarray().reshape(-1))
        except (av.error.EOFError, av.error.BlockingIOError, EOFError):
            break
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)


def render(plan: "list[Phrase]", seconds: float, speak, can_pace: bool = True):
    """Say each phrase so it fits its time and place it on a timeline as long as the recording.

    `speak(text, pace)` returns (samples, sample_rate); pace 1.0 is the voice's normal speed, 1.2 is 20% faster.
    Returns (samples, sample_rate, spans), where spans are the (start, end) seconds of each spoken phrase.
    """
    import numpy as np
    clips, sr = [], None
    for i, p in enumerate(plan):
        target = max(0.3, p.end - p.start)
        y, sr = speak(p.text, 1.0)
        y = trim(np.asarray(y, dtype=np.float32), sr)
        ratio = len(y) / sr / target  # > 1: the voice is slower than the speaker
        if can_pace and abs(ratio - 1) > 0.08:
            y, sr = speak(p.text, min(FASTEST, max(SLOWEST, ratio)))
            y = trim(np.asarray(y, dtype=np.float32), sr)
            ratio = len(y) / sr / target
        if abs(ratio - 1) > 0.04:
            y = stretch(y, sr, min(STRETCH[1], max(STRETCH[0], ratio)))
        room = (plan[i + 1].start if i + 1 < len(plan) else seconds) - p.start - 0.05
        if room > 0.2 and len(y) / sr > room:  # never run into the next phrase if it can be helped
            y = stretch(y, sr, min(SQUEEZE, len(y) / sr / room))
        clips.append(y)

    if sr is None:
        return np.zeros(int(seconds * 24000), dtype=np.float32), 24000, []
    out = np.zeros(int(round(seconds * sr)), dtype=np.float32)
    spans, cursor = [], 0
    for p, y in zip(plan, clips):
        at = max(int(round(p.start * sr)), cursor)
        if at + len(y) > len(out):
            out = np.concatenate([out, np.zeros(at + len(y) - len(out), dtype=np.float32)])
        out[at:at + len(y)] = y
        spans.append((at / sr, (at + len(y)) / sr))
        cursor = at + len(y)
    if len(out) > int(round(seconds * sr)) * 1.01:  # ran over: fit everything into the recording's length
        speed = len(out) / (seconds * sr)
        out = stretch(out, sr, speed)
        spans = [(a / speed, b / speed) for a, b in spans]
    return _exact(out, int(round(seconds * sr))), sr, spans


def finish(samples, sr: int, spans: "list[tuple[float, float]]", seconds: float):
    """After voice conversion: exactly the recording's length, and silence where the speaker was silent."""
    import numpy as np
    y = _exact(np.asarray(samples, dtype=np.float32), int(round(seconds * sr)))
    keep = np.zeros(len(y), dtype=np.float32)
    fade = max(1, int(FADE * sr))
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    for a, b in spans:
        i, j = max(0, int(a * sr) - fade), min(len(y), int(b * sr) + fade)
        if j <= i:
            continue
        keep[i:j] = 1
        n = min(fade, (j - i) // 2)
        keep[i:i + n] = np.minimum(keep[i:i + n], ramp[:n]) if i > 0 else keep[i:i + n]
        keep[j - n:j] = np.minimum(keep[j - n:j], ramp[:n][::-1]) if j < len(y) else keep[j - n:j]
    return y * keep


def _exact(samples, n: int):
    import numpy as np
    if len(samples) >= n:
        return samples[:n]
    return np.concatenate([samples, np.zeros(n - len(samples), dtype=np.float32)])
