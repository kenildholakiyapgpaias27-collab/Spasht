"""Command-line conversion.

    python -m spasht.cli input.wav -o out.wav --accent UK --glossary "Acme, ARR"
"""
import argparse
import shutil

from spasht.pipeline import Options, VoiceSource, convert


def main() -> None:
    p = argparse.ArgumentParser(description="Spasht: accent conversion in your own voice")
    p.add_argument("audio")
    p.add_argument("-o", "--out", default="spasht_out.wav")
    p.add_argument("--accent", default="us", help="accent id, e.g. us, uk, au, ref:nigerian, custom (see --list-accents)")
    p.add_argument("--accent-clip", help="for --accent custom: a 10-20 s clip of the accent")
    p.add_argument("--list-accents", action="store_true")
    p.add_argument("--base-voice", choices=["Male", "Female"], default="Male")
    p.add_argument("--pace", type=int, default=None,
                   help="words per minute; by default the result keeps your own timing and pauses")
    p.add_argument("--voice", choices=[v.value for v in VoiceSource], default="clip")
    p.add_argument("--glossary", default="")
    p.add_argument("--no-verify", action="store_true")
    a = p.parse_args()
    if a.list_accents:
        from spasht import accents
        for acc in accents.all_accents():
            print(f"{acc.id:22s} {acc.label}")
        return

    r = convert(a.audio, Options(a.accent, a.base_voice, a.pace, VoiceSource(a.voice), a.glossary, not a.no_verify,
                                custom_accent_clip=a.accent_clip))
    shutil.copy(r.output_audio, a.out)
    print(f"Accent     : {r.accent_name}")
    print(f"Transcript : {r.transcript}")
    if r.raw_transcript != r.transcript:
        print(f"  (Whisper : {r.raw_transcript})")
    print("Protected  :", ", ".join(f"{c} [{l}]" for c, l in r.entities if l) or "none")
    if r.voice_match is not None:
        print(f"Voice match: {r.voice_match:.0%}")
    if r.lock_checks:
        print("Lock check :", "all terms verified" if r.lock_ok else f"CHECK {', '.join(r.missing_terms)}")
    print("Timings    :", " · ".join(f"{k} {v:.1f}s" for k, v in r.timings.items()))
    print(f"Saved      : {a.out}")


if __name__ == "__main__":
    main()
