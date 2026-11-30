"""Meaning Lock verification: re-transcribe the output audio and confirm every protected term survived.

Catches failures in the accent render and the voice clone (e.g. a number swallowed or a
name garbled), so the user is warned before the client hears it. Both sides are normalized
first, so formatting differences ("five" vs "5", "$12,500" vs "12500 dollars") never count as misses.
"""
from spasht import asr, meaning_lock, textnorm


def check(input_text: str, output_audio: str, glossary: str = "", model: str | None = None) -> list[tuple[str, bool]]:
    """Return [(protected_term, found_in_output), ...]."""
    heard = textnorm.normalize(asr.transcribe(output_audio, glossary, model=model, engine="whisper"))  # local: free
    return [(chunk, textnorm.contains(heard, chunk))
            for chunk, label in meaning_lock.highlight(input_text, glossary) if label]
