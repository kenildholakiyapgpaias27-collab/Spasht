"""Build the accent bank: one ~15 s reference clip of real speech per accent, from EDACC (CC BY-SA 4.0).

For each accent, picks the speaker with the most usable lines and joins consecutive lines into a
12-18 s clip. Writes accents/<slug>.wav and accents/bank.json (attribution included).

    .venv/bin/python -m eval.fetch_accent_bank
"""
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

API = "https://datasets-server.huggingface.co/filter"
OUT = Path("accents")
SR = 24000
TARGET_S, MAX_S = 12.0, 18.0

# EDACC accent label -> (slug, display name, region). Ordered as shown in the app.
ACCENTS = {
    "Mainstream US English": ("us-general", "American (General US)", "North America"),
    "Southern British English": ("uk-southern", "British (Southern England)", "British Isles"),
    "Scottish English": ("scottish", "Scottish", "British Isles"),
    "Irish English": ("irish", "Irish", "British Isles"),
    "South African English": ("south-african", "South African", "Africa"),
    "Nigerian English": ("nigerian", "Nigerian", "Africa"),
    "Kenyan English": ("kenyan", "Kenyan", "Africa"),
    "Ghanain English": ("ghanaian", "Ghanaian", "Africa"),
    "Jamaican English": ("jamaican", "Jamaican", "Caribbean"),
    "Indian English": ("indian", "Indian", "South Asia"),
    "Egyptian": ("arabic-egypt", "Arabic (Egypt)", "Middle East"),
    "Israeli": ("hebrew-israel", "Hebrew (Israel)", "Middle East"),
    "Spanish": ("spanish", "Spanish (Spain)", "Europe"),
    "Catalan": ("catalan", "Catalan", "Europe"),
    "French": ("french", "French", "Europe"),
    "German": ("german", "German", "Europe"),
    "Dutch": ("dutch", "Dutch", "Europe"),
    "Italian": ("italian", "Italian", "Europe"),
    "Romanian": ("romanian", "Romanian", "Europe"),
    "Bulgarian": ("bulgarian", "Bulgarian", "Europe"),
    "Lithuanian": ("lithuanian", "Lithuanian", "Europe"),
    "Latin American": ("latin-american", "Latin American Spanish", "Latin America"),
    "Brazilian": ("brazilian", "Brazilian Portuguese", "Latin America"),
    "Chinese": ("chinese", "Chinese (Mandarin)", "East & Southeast Asia"),
    "Japanese": ("japanese", "Japanese", "East & Southeast Asia"),
    "Vietnamese": ("vietnamese", "Vietnamese", "East & Southeast Asia"),
    "Indonesian": ("indonesian", "Indonesian", "East & Southeast Asia"),
}


def _get(url: str, tries: int = 8):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "spasht-eval"}), timeout=170) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                raise
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def rows_for(accent: str, split: str, limit: int = 60) -> list[dict]:
    q = urllib.parse.urlencode({"dataset": "edinburghcstr/edacc", "config": "default", "split": split,
                                "where": f"\"accent\"='{accent}'", "offset": 0, "length": limit})
    return [r["row"] for r in json.loads(_get(f"{API}?{q}")).get("rows", [])]


def build_clip(rows: list[dict]) -> tuple[np.ndarray, dict] | None:
    by_spk = defaultdict(list)
    for r in rows:
        if "IGNORE" in r["text"] or len(r["text"].split()) < 4:
            continue
        by_spk[r["speaker"]].append(r)
    if not by_spk:
        return None
    spk, lines = max(by_spk.items(), key=lambda kv: len(kv[1]))
    parts, total, texts = [], 0.0, []
    gap = np.zeros(int(0.25 * SR), dtype=np.float32)
    for r in lines:
        y, sr = sf.read(io.BytesIO(_get(r["audio"][0]["src"])), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        if total + len(y) / SR > MAX_S:
            continue
        parts += [y, gap]; total += len(y) / SR + 0.25; texts.append(r["text"])
        if total >= TARGET_S:
            break
    if total < 5:
        return None
    clip = np.concatenate(parts)
    clip = 0.9 * clip / (np.abs(clip).max() + 1e-9)
    return clip, {"speaker": spk, "gender": lines[0]["gender"], "raw_accent": lines[0]["raw_accent"],
                  "seconds": round(total, 1), "text": " / ".join(texts)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bank = json.loads((OUT / "bank.json").read_text(encoding="utf-8")) if (OUT / "bank.json").exists() else {}
    for label, (slug, name, region) in ACCENTS.items():
        if slug in bank and (OUT / f"{slug}.wav").exists():
            print(f"have   {name}"); continue
        built = None
        for split in ("test", "validation"):
            try:
                built = build_clip(rows_for(label, split))
            except Exception as e:
                print(f"  {split}: {type(e).__name__} {str(e)[:80]}")
            if built:
                break
        if not built:
            print(f"SKIP   {name}: no usable clip"); continue
        clip, meta = built
        sf.write(OUT / f"{slug}.wav", clip, SR)
        bank[slug] = {"name": name, "region": region, "edacc_label": label, **meta,
                      "source": "EDACC (Edinburgh International Accents of English Corpus), CC BY-SA 4.0"}
        (OUT / "bank.json").write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved  {name:28s} {meta['seconds']:4.1f}s  {meta['raw_accent']}", flush=True)


if __name__ == "__main__":
    main()
