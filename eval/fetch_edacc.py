"""Fetch a sample of real Indian-English utterances from EDACC (edinburghcstr/edacc, CC BY-SA 4.0).

Uses the Hugging Face datasets-server API to pull individual clips instead of the 7 GB dataset.
Writes eval/real/edacc/*.wav and eval/real/edacc/manifest.csv (file,text,glossary,terms,speaker,source).

    .venv/bin/python -m eval.fetch_edacc [n_clips]
"""
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://datasets-server.huggingface.co/filter"
OUT = Path("eval/real/edacc")
MIN_WORDS = 6


def _get(params: dict, tries: int = 8) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "spasht-eval"}), timeout=170) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>|\[[^\]]+\]", " ", text)   # drop <laugh>, [noise] style tags
    return re.sub(r"\s+", " ", text).strip()


def main(n: int = 80) -> None:
    rows, offset = [], 0
    while True:
        print(f"  page at row {offset}", flush=True)
        d = _get({"dataset": "edinburghcstr/edacc", "config": "default", "split": "test",
                  "where": "\"accent\"='Indian English'", "offset": offset, "length": 20})
        batch = d.get("rows", [])
        rows += [r["row"] for r in batch]
        offset += len(batch)
        if not batch or offset >= d.get("num_rows_total", 0):
            break

    usable = defaultdict(list)
    for r in rows:
        t = clean(r["text"])
        if "IGNORE" in t or len(t.split()) < MIN_WORDS:
            continue
        usable[r["speaker"]].append((t, r["audio"][0]["src"], r["gender"]))
    print(f"{len(rows)} Indian-English rows, {sum(map(len, usable.values()))} usable, {len(usable)} speakers")

    picked, i = [], 0  # round-robin across speakers
    while len(picked) < n and any(usable.values()):
        for spk in list(usable):
            if usable[spk] and len(picked) < n:
                picked.append((spk, *usable[spk].pop(0)))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "text", "glossary", "terms", "speaker", "source"])
        for i, (spk, text, src, gender) in enumerate(picked):
            name = f"edacc_{i:03d}.wav"
            for attempt in range(4):
                try:
                    urllib.request.urlretrieve(src, OUT / name)
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(3)
            w.writerow([name, text.capitalize(), "", "", f"{spk} ({gender})", "EDACC CC BY-SA 4.0"])
    print(f"saved {len(picked)} clips to {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 80)
