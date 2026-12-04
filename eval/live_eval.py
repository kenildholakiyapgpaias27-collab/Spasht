"""How far behind is live mode? Plays a recording into it at real speaking speed and times every word.

    python -m eval.live_eval me.wav [--own-voice] [--accent uk] [--save heard.wav]

No microphone or speaker is used. The recording arrives in real time, and each result takes as long to
"play" as it would in a meeting. Whisper then finds when each word was said and when listeners heard it,
so the numbers include everything: waiting for a pause, converting, and waiting for earlier phrases.

    delay   seconds from a word being said to listeners hearing it (middle, 90% of words, and worst)
    lost    words listeners never heard correctly, compared with what Whisper hears in the recording.
            Includes words cut off or skipped by live mode and words misheard along the way.
    end     seconds from the end of your speech to the end of what listeners hear
"""
import argparse
import difflib
import json
import time

import numpy as np


def words(path_or_samples) -> list[tuple[str, float]]:
    """[(word, when it starts)], using local Whisper."""
    from spasht import asr
    from spasht.textnorm import normalize
    segments, _ = asr._model().transcribe(path_or_samples, language="en", beam_size=5, word_timestamps=True,
                                          vad_filter=True, condition_on_previous_text=False)
    out = []
    for segment in segments:
        for w in segment.words:
            out += [(piece, w.start) for piece in normalize(w.word).split()]
    return out


def compare(said: list[tuple[str, float]], heard: list[tuple[str, float]]) -> dict:
    """Match the two word lists in order and measure each matched word's delay."""
    match = difflib.SequenceMatcher(None, [w for w, _ in said], [w for w, _ in heard], autojunk=False)
    delays = [heard[b + k][1] - said[a + k][1] for a, b, n in match.get_matching_blocks() for k in range(n)]
    delays = [d for d in delays if d > 0]  # a word can't be heard before it's said: a wrong match
    if not delays:
        return {"words": len(said), "lost": 1.0, "delay_median": None, "delay_p90": None, "delay_max": None}
    return {"words": len(said), "lost": 1 - len(delays) / max(1, len(said)), "delay_median": float(np.median(delays)),
            "delay_p90": float(np.percentile(delays, 90)), "delay_max": float(max(delays))}


def run(samples: np.ndarray, accent: str, own_voice: bool, voice_sample: "str | None" = None) -> dict:
    """Feed 16 kHz samples to a live session in real time. Returns the timings and what listeners heard."""
    from spasht import live
    played: list[tuple[float, np.ndarray, int]] = []
    began = [0.0]

    def microphone():
        began[0] = time.monotonic()
        for i in range(0, len(samples) - live.FRAME + 1, live.FRAME):
            wait = began[0] + (i + live.FRAME) / live.SR - time.monotonic()  # a frame arrives once it's been said
            if wait > 0:
                time.sleep(wait)
            yield samples[i:i + live.FRAME]

    def speaker(audio, sr):  # like a real device: returns when the sound has finished playing
        start = time.monotonic() - began[0]
        played.append((start, np.asarray(audio, dtype=np.float32), sr))
        time.sleep(max(0.0, start + len(audio) / sr - (time.monotonic() - began[0])))

    session = live.LiveSession(accent, own_voice=own_voice, voice_sample=voice_sample, source=microphone(), sink=speaker)
    session.start()
    session.wait()
    if session.status.error:
        raise SystemExit(f"Live mode stopped: {session.status.error}")

    import librosa
    end = max((s + len(a) / sr for s, a, sr in played), default=0.0)
    heard = np.zeros(int((end + 0.5) * live.SR), dtype=np.float32)
    for start, audio, sr in played:
        audio = audio if sr == live.SR else librosa.resample(audio, orig_sr=sr, target_sr=live.SR)
        at = int(start * live.SR)
        heard[at:at + len(audio)] += audio[:max(0, len(heard) - at)]
    result = compare(words(samples), words(heard)) if played else compare(words(samples), [])
    return {**result, "end": end - len(samples) / live.SR, "played": len(played),
            "shown_delay": session.status.last_delay, "heard": heard, "session": session}


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure live mode's delay, word by word.")
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--accent", default="uk")
    parser.add_argument("--own-voice", action="store_true")
    parser.add_argument("--save", help="save what listeners heard (last recording) as a WAV file")
    args = parser.parse_args()

    import librosa
    import soundfile as sf

    from spasht import live, pipeline, asr, tts, voice_clone
    asr.load()
    tts.load_quick_engine([args.accent])
    voice_clone._vc()
    pipeline.rehearse()
    print(f"{'recording':24s} {'words':>5s} {'lost':>6s} {'delay: middle':>14s} {'90%':>6s} {'worst':>6s} {'end':>6s} "
          f"{'phrases':>8s} {'delay shown':>12s}")
    for path in args.recordings:
        samples, _ = librosa.load(path, sr=live.SR)
        r = run(samples, args.accent, args.own_voice)
        heard = r.pop("heard")
        r.pop("session")
        number = lambda x: "n/a" if x is None else f"{x:.1f}"
        print(f"{path.replace(chr(92), '/').split('/')[-1]:24s} {r['words']:5d} {r['lost']:6.1%} {number(r['delay_median']):>14s} "
              f"{number(r['delay_p90']):>6s} {number(r['delay_max']):>6s} {number(r['end']):>6s} {r['played']:8d} "
              f"{number(r['shown_delay']):>12s}", flush=True)
        print("JSON " + json.dumps(r), flush=True)
        if args.save:
            sf.write(args.save, heard, live.SR)


if __name__ == "__main__":
    main()
