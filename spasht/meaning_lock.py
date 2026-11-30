"""Meaning Lock (v1): find the words that must survive conversion unchanged.

Rule-based for the MVP: money, percentages, numbers, emails, and proper names.
Later step: swap for spaCy/NER plus a second ASR pass that verifies the output audio.
"""
import re

# Order matters: earlier patterns win when spans overlap.
PATTERNS = [
    ("MONEY", r"(?:[₹$£€]|\bRs\.?\s?|\bINR\s?|\bUSD\s?)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|K|million|billion|crore|lakh|thousand))?"
              r"|\b\d[\d,]*(?:\.\d+)?\s?(?:million|billion|crore|lakh|thousand)?\s?(?:rupees|dollars|pounds|euros)\b"
              r"|\b\d[\d,]*(?:\.\d+)?\s?(?:crore|lakh)\b"),
    ("PERCENT", r"\b\d+(?:\.\d+)?\s?(?:%|percent\b)"),
    ("EMAIL", r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    ("NUMBER", r"\b\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|k|K))?\b"),
    ("TERM", r"\b[A-Z]{2,}s?\b"),  # acronyms: ARR, SaaS-style, KPI
    ("NAME", r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*\b"),
]

# Capitalised words that are not names.
_NOT_NAMES = {"I", "I'm", "Hi", "Hello", "Thanks", "Thank", "Yes", "No", "Okay", "So", "And", "But", "We", "Our"}


def find_entities(text: str, glossary: str = "") -> list[tuple[int, int, str]]:
    taken = [False] * len(text)
    spans = []
    terms = sorted((t.strip() for t in glossary.split(",") if t.strip()), key=len, reverse=True)
    glossary_pats = [("GLOSSARY", r"(?i)\b" + re.escape(t) + r"\b") for t in terms]
    for label, pat in glossary_pats + PATTERNS:
        for m in re.finditer(pat, text):
            s, e = m.span()
            if any(taken[s:e]):
                continue
            if label == "NAME" and m.group(0) in _NOT_NAMES:
                continue
            spans.append((s, e, label))
            for i in range(s, e):
                taken[i] = True
    return sorted(spans)


def highlight(text: str, glossary: str = "") -> list[tuple[str, str | None]]:
    """Format for gr.HighlightedText: [(chunk, label_or_None), ...]."""
    out, pos = [], 0
    for s, e, label in find_entities(text, glossary):
        if s > pos:
            out.append((text[pos:s], None))
        out.append((text[s:e], label))
        pos = e
    if pos < len(text):
        out.append((text[pos:], None))
    return out
