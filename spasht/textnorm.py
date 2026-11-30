"""Text clean-up shared by the pipeline, the Meaning Lock check and the benchmark.

- tidy():      fix Whisper transcript artefacts before anyone sees them
- normalize(): canonical form for comparing two transcripts ("five" == "5", "$12,500" == "12500 dollars")
"""
import re

_normalizer = None


def normalize(text: str) -> str:
    """Whisper's standard English normalizer (lower-case, numbers as digits, currency/percent unified)."""
    global _normalizer
    if _normalizer is None:  # transformers is slow to import; load on first use
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        _normalizer = EnglishTextNormalizer({})
    return _normalizer(text)


# "48000 213" -> "48213": Whisper sometimes writes "forty-eight thousand two hundred thirteen"
# as a round thousand followed by the remainder. Only merge when the remainder fits (< 1000).
_SPLIT_THOUSANDS = re.compile(r"\b(\d{1,3}(?:,?000)+) (\d{1,3})\b(?![,.]?\d)")


def _merge(m: re.Match) -> str:
    big, small = int(m.group(1).replace(",", "")), int(m.group(2))
    return str(big + small) if small < 1000 else m.group(0)


def tidy(text: str) -> str:
    text = text.replace("�", "")               # stray undecodable byte at segment ends
    text = _SPLIT_THOUSANDS.sub(_merge, text)
    return re.sub(r"\s+", " ", text).strip()


def contains(haystack_norm: str, needle: str) -> bool:
    """Is `needle` (raw term) present in an already-normalized transcript, on word boundaries?"""
    n = normalize(needle)
    if not n:
        return True
    return re.search(r"(?<![\w$])" + re.escape(n) + r"(?![\w%])", haystack_norm) is not None
