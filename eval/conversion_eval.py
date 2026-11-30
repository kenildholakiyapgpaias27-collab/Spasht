"""Speed and quality of voice conversion, for comparing settings.

    python -m eval.conversion_eval me.wav [friend.wav ...] [--setting decoder:steps:example_seconds ...] [--accent-id]

Every setting converts the same stock clips for the same speakers, so rows compare directly. Reported:
    s/10s   seconds of work per 10 s of speech (transcription and the stock voice are not included)
    voice   how closely the result matches the speaker (cosine similarity, up to 1)
    WER     words a separate Whisper pass gets wrong in the result, against the text that was spoken
    UK, US  results heard as British / North American (needs --accent-id; read eval/accent_id.py first)

Example: python -m eval.conversion_eval me.wav --setting standard:10:10 --setting fast:2:3
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

TEXTS = [
    "Thanks for joining the call today. I wanted to share a short update on the project with everyone.",
    "We finished the first part last week, and the team is now working hard on the other half of the plan.",
    "Could you please send the new contract to Sarah before Friday afternoon, so that we can start on time?",
    "The report shows that sales grew by twelve percent, mostly because of our new customers.",
    "I would like to go through the budget first, and then answer any questions you might have.",
    "If that sounds good to you, I will send a short summary and the next steps after this call.",
]
ACCENTS = ["uk", "us", "au", "ie", "za"]
RESULTS = Path("eval/results/conversion.json")


def parse_setting(text: str) -> tuple[str, int, float]:
    decoder, steps, seconds = text.split(":")
    if decoder not in ("standard", "fast"):
        raise argparse.ArgumentTypeError("the decoder must be 'standard' or 'fast'")
    return decoder, int(steps), float(seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare voice-conversion settings.")
    parser.add_argument("recordings", nargs="+", help="one recording per speaker, 10 s or longer")
    parser.add_argument("--setting", type=parse_setting, action="append", help="decoder:steps:example_seconds")
    parser.add_argument("--accent-id", action="store_true", help="also score British and American")
    args = parser.parse_args()

    import jiwer
    import numpy as np
    import soundfile as sf
    import torch

    from spasht import asr, audio, config, tts, voice_clone, workspace
    from spasht.textnorm import normalize

    judge = None
    if args.accent_id:
        from eval.accent_id import TARGETS, AccentID
        judge = AccentID()

    def score(path: str, accent: str, text: str, reference: str, seconds: float) -> dict:
        row = {"accent": accent, "seconds": seconds, "length": sf.info(path).duration,
               "voice": voice_clone.voice_match(path, reference),
               "wer": jiwer.wer(normalize(text), normalize(asr.transcribe(path, engine="whisper")))}
        if judge and accent in TARGETS:
            probs = judge(path)
            row["hit"] = max(probs, key=probs.get) in TARGETS[accent]
        return row

    def report(name: str, rows: list[dict]) -> dict:
        out = {"setting": name, "clips": len(rows), "voice": float(np.mean([r["voice"] for r in rows])),
               "wer": float(np.mean([r["wer"] for r in rows])),
               "s_per_10s": 10 * sum(r["seconds"] for r in rows) / sum(r["length"] for r in rows)}
        for accent in ("uk", "us"):
            hits = [r["hit"] for r in rows if r["accent"] == accent and "hit" in r]
            out[accent] = f"{sum(hits)}/{len(hits)}" if hits else "n/a"
        print(f"{name:34s} {out['s_per_10s']:6.2f} {out['voice']:7.3f} {out['wer']:7.1%} {out['uk']:>6s} {out['us']:>6s}", flush=True)
        return out

    people = [audio.prepare(path) for path in args.recordings]
    clips = [(person, accent, text, tts.synthesize(text, accent, person.stock_voice))
             for person in people for accent in ACCENTS for text in TEXTS]
    print(f"{len(people)} speaker(s), {len(clips)} clips, on {voice_clone._device()}\n")
    print(f"{'setting':34s} {'s/10s':>6s} {'voice':>7s} {'WER':>7s} {'UK':>6s} {'US':>6s}")
    results = [report("stock voice, before conversion",
                      [score(path, accent, text, person.voice_path, 0.0) for person, accent, text, path in clips])]

    default = (config.VC_DECODER, config.VC_STEPS, config.VC_EXAMPLE_SECONDS)
    for decoder, steps, seconds in args.setting or [default]:
        config.VC_DECODER, config.VC_STEPS, config.VC_EXAMPLE_SECONDS = decoder, steps, seconds
        voice_clone.unload()
        voices = {id(p): voice_clone.prepare_voice(p.voice_path) for p in people}
        workspace.remove(voice_clone.clone(clips[0][3], voices[id(clips[0][0])]))  # warm-up, not counted
        rows = defaultdict(list)
        for person, accent, text, path in clips:
            torch.manual_seed(0)  # the decoder starts from random noise: use the same noise for every setting
            start = time.perf_counter()
            out = voice_clone.clone(path, voices[id(person)])
            rows["all"].append(score(out, accent, text, person.voice_path, time.perf_counter() - start))
            workspace.remove(out)
        results.append(report(f"{decoder}, {steps or 'default'} steps, {seconds:g} s example", rows["all"]))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({"device": voice_clone._device(), "when": time.strftime("%Y-%m-%d"),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
