"""ASR accuracy benchmark on Indian-English clips with known text.

Usage: .venv/bin/python -m eval.asr_eval [model ...] [--set synthetic|edacc|team|all] [--correct] [-v]
       model = a Whisper size (base.en, small.en, large-v3-turbo, ...) or "wispr" for the Wispr Flow API
Reports word error rate (WER), protected-term accuracy and speed per model, and saves
eval/results/<set>.json for the app's Test Bench tab.

Sets: "synthetic" = macOS Indian-English voices reading business lines (CASES below);
any folder eval/real/<name>/ with a manifest.csv (file,text,glossary,terms) is a real set,
e.g. eval/real/edacc (EDACC corpus) and eval/real/team (recorded in the app's Test Bench).
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import jiwer

CLIPS = Path("eval/clips")
VOICES = ["Rishi", "Aman", "Tara"]

# (text, glossary, terms that must come through exactly)
CASES = [
    ("Hi, I'm Rohan, founder of Acme. We are at 2 million dollars ARR with 25 percent month on month growth.",
     "Acme, ARR, Rohan", ["Rohan", "Acme", "ARR", "25%"]),
    ("Our CAC payback is 7 months and net revenue retention is 118 percent.",
     "CAC", ["CAC", "7", "118%"]),
    ("Priyanka from Zentrix will share the Kubernetes migration plan by Thursday.",
     "Priyanka, Zentrix, Kubernetes", ["Priyanka", "Zentrix", "Kubernetes", "Thursday"]),
    ("We closed the Series A at 6 million dollars, led by Peak XV and Lightspeed.",
     "Peak XV, Lightspeed", ["6 million", "Peak XV", "Lightspeed"]),
    ("Please send the SOW to Venkatesh before we sign the MSA with Globex.",
     "SOW, Venkatesh, MSA, Globex", ["SOW", "Venkatesh", "MSA", "Globex"]),
    ("The EBITDA margin improved to 14 percent after we moved workloads off AWS.",
     "EBITDA, AWS", ["EBITDA", "14%", "AWS"]),
    ("Your ticket number is 58217 and the refund of 129 dollars will reach you in 3 days.",
     "", ["58217", "129", "3"]),
    ("Anirudh will demo the Salesforce integration to the Tata Steel procurement team.",
     "Anirudh, Salesforce, Tata Steel", ["Anirudh", "Salesforce", "Tata Steel"]),
    ("We need the PRD signed off so Meenakshi's team can start the sprint on Monday.",
     "PRD, Meenakshi", ["PRD", "Meenakshi", "Monday"]),
    ("Churn dropped from 4.5 percent to 2 percent after we launched the onboarding flow in Figma.",
     "Figma", ["4.5%", "2%", "Figma"]),
]


def make_clips():
    CLIPS.mkdir(parents=True, exist_ok=True)
    for i, (text, _, _) in enumerate(CASES):
        out = CLIPS / f"case{i:02d}.wav"
        if not out.exists():
            # Render to AIFF first: `say` writing 16 kHz WAV directly clips the start of the sentence.
            import librosa
            import soundfile as sf
            aiff = out.with_suffix(".aiff")
            subprocess.run(["say", "-v", VOICES[i % 3], "-o", str(aiff), text], check=True)
            y, sr = librosa.load(aiff, sr=16000)
            sf.write(out, y, sr)
            aiff.unlink()


# Whisper's standard normalizer: "two million dollars" == "$2 million", "I'm" == "I am", etc.
from spasht.textnorm import normalize as _norm  # same normalizer the app's lock check uses
REAL = Path("eval/real")
RESULTS = Path("eval/results")


def load_set(name: str) -> list[tuple[str, str, str, list[str]]]:
    """-> [(wav_path, reference_text, glossary, protected_terms), ...]"""
    if name == "synthetic":
        make_clips()
        return [(str(CLIPS / f"case{i:02d}.wav"), t, g, terms) for i, (t, g, terms) in enumerate(CASES)]
    folder = REAL / name
    with open(folder / "manifest.csv", newline="", encoding="utf-8") as f:
        return [(str(folder / r["file"]), r["text"], r.get("glossary", ""),
                 [t.strip() for t in (r.get("terms") or "").split(";") if t.strip()])
                for r in csv.DictReader(f) if (folder / r["file"]).exists()]


def available_sets() -> list[str]:
    return ["synthetic"] + sorted(p.parent.name for p in REAL.glob("*/manifest.csv"))


def term_hit(term: str, hyp: str) -> bool:
    h = hyp.lower().replace(",", "").replace(" percent", "%").replace("percent", "%")
    return term.lower().replace(",", "") in h


def run(model: str, cases, use_glossary: bool = True, correct: bool = False):
    from spasht import asr
    if model == "wispr":  # Wispr Flow cloud API: call it directly so failures show instead of falling back
        from spasht import asr_wispr
        if not asr_wispr.configured():
            raise SystemExit("Set WISPR_API_KEY (or put it in .env) to benchmark Wispr Flow.")
        transcribe = lambda path, gloss: asr_wispr.transcribe(path, gloss)
    else:
        asr.load(model)  # load outside timing
        transcribe = lambda path, gloss: asr.transcribe(path, gloss, model=model, engine="whisper")
    refs, hyps, hits, total, secs = [], [], 0, 0, 0.0
    misses = []
    for path, text, gloss, terms in cases:
        t = time.time()
        hyp = transcribe(path, gloss if use_glossary else "")
        if correct:
            from spasht import glossary as g
            hyp = g.correct(hyp, gloss)
        secs += time.time() - t
        refs.append(_norm(text)); hyps.append(_norm(hyp))
        for term in terms:
            total += 1
            if term_hit(term, hyp):
                hits += 1
            else:
                misses.append(f"{term!r} in: {hyp}")
    keep = [i for i, r in enumerate(refs) if r.strip()]
    wer = jiwer.wer([refs[i] for i in keep], [hyps[i] for i in keep])
    return wer, (hits / total if total else None), secs / len(cases), misses


def benchmark(models: list[str], set_name: str, correct: bool = False, verbose: bool = False) -> dict:
    cases = load_set(set_name)
    out = {"set": set_name, "clips": len(cases), "when": time.strftime("%Y-%m-%d %H:%M"), "models": []}
    for m in models:
        wer, acc, s, misses = run(m, cases, correct=correct)
        out["models"].append({"model": m, "wer": wer, "terms": acc, "sec_per_clip": s})
        terms = f"terms {acc:6.1%}" if acc is not None else "terms    n/a"
        print(f"[{set_name}] {m:18s} WER {wer:6.1%}  {terms}  {s:4.1f}s/clip  ({len(cases)} clips)", flush=True)
        if verbose:
            for x in misses:
                print("    miss", x)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{set_name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import os
    _env = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(_env):  # same .env the app reads, so WISPR_API_KEY works here too
        for _l in open(_env, encoding="utf-8"):
            if "=" in _l and not _l.lstrip().startswith("#"):
                _k, _v = _l.split("=", 1); os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    set_arg = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "synthetic"
    if set_arg in args:
        args.remove(set_arg)
    sets = available_sets() if set_arg == "all" else [set_arg]
    for st in sets:
        benchmark(args or ["base.en"], st, "--correct" in sys.argv, "-v" in sys.argv)
