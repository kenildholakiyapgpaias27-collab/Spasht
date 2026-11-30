"""Which macOS voices speak *English* intelligibly? Renders business lines in every candidate voice,
transcribes them with Whisper and reports word error rate. (macOS only.) Accents above the cut-off are hidden in the app.

    .venv/bin/python -m eval.accent_eval            # writes eval/results/accents.json
"""
import json
import subprocess
import tempfile
from pathlib import Path

import jiwer

from spasht import asr
from spasht.textnorm import normalize

LINES = [
    "Hi, I'm Rohan, founder of Acme. We grew 25 percent last quarter.",
    "Please send the contract to Sarah before Friday.",
    "The invoice is twelve thousand five hundred dollars.",
]

# (voice, locale) candidates: every non-novelty system voice that might read English.
CANDIDATES = [
    ("Samantha", "en_US"), ("Reed (English (US))", "en_US"), ("Daniel", "en_GB"), ("Shelley (English (UK))", "en_GB"),
    ("Karen", "en_AU"), ("Moira", "en_IE"), ("Tessa", "en_ZA"), ("Rishi", "en_IN"), ("Tara (English (India))", "en_IN"),
    ("Majed", "ar_001"), ("Amélie", "fr_CA"), ("Reed (French (Canada))", "fr_CA"), ("Thomas", "fr_FR"),
    ("Mónica", "es_ES"), ("Paulina", "es_MX"), ("Reed (Spanish (Mexico))", "es_MX"), ("Anna", "de_DE"),
    ("Reed (German (Germany))", "de_DE"), ("Alice", "it_IT"), ("Luciana", "pt_BR"), ("Joana", "pt_PT"),
    ("Kyoko", "ja_JP"), ("Reed (Japanese (Japan))", "ja_JP"), ("Yuna", "ko_KR"), ("Tingting", "zh_CN"),
    ("Reed (Chinese (China mainland))", "zh_CN"), ("Meijia", "zh_TW"), ("Lekha", "hi_IN"), ("Vani", "ta_IN"),
    ("Geeta", "te_IN"), ("Soumya", "kn_IN"), ("Piya", "bn_IN"), ("Milena", "ru_RU"), ("Yelda", "tr_TR"),
    ("Carmit", "he_IL"), ("Xander", "nl_NL"), ("Alva", "sv_SE"), ("Zosia", "pl_PL"), ("Damayanti", "id_ID"),
    ("Amira", "ms_MY"), ("Kanya", "th_TH"), ("Linh", "vi_VN"), ("Melina", "el_GR"), ("Satu", "fi_FI"),
]


def render(voice: str, text: str) -> str | None:
    aiff = tempfile.NamedTemporaryFile(suffix=".aiff", delete=False).name
    try:
        subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True, capture_output=True, timeout=30)
        return aiff
    except Exception:
        return None


def main() -> None:
    asr.load()
    out = []
    for voice, loc in CANDIDATES:
        refs, hyps = [], []
        for line in LINES:
            path = render(voice, line)
            if not path:
                break
            refs.append(normalize(line)); hyps.append(normalize(asr.transcribe(path)))
            Path(path).unlink(missing_ok=True)
        if len(hyps) != len(LINES):
            print(f"{voice:34s} {loc:7s} not installed"); continue
        wer = jiwer.wer(refs, hyps)
        out.append({"voice": voice, "locale": loc, "wer": round(wer, 3), "sample": hyps[0]})
        print(f"{voice:34s} {loc:7s} WER {wer:6.1%}   {hyps[0][:70]}", flush=True)
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path("eval/results/accents.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
