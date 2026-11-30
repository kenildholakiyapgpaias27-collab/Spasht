"""Glossary correction: snap near-miss transcriptions back to the user's known terms.

e.g. "Zentrics" -> "Zentrix", "a r r" -> "ARR", "Kubernetis" -> "Kubernetes".
Conservative on purpose: a wrong "correction" is worse than a miss, so common
English words are never replaced unless the match is near-exact.
"""
import re
from difflib import SequenceMatcher

COMMON = set("""a an the and or but if of to in on at by for with from as is are was were be been am i we you
he she it they our your their my me us them this that these those there here air are our hour one won
day may can will would should could have has had do does did not no yes so up out off over all any
""".split())

_LETTER = {c: n for c, n in zip("abcdefghijklmnopqrstuvwxyz",
           "ay bee see dee ee ef gee aitch eye jay kay el em en oh pee cue ar es tee you vee doubleyou ex why zee".split())}


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _spoken(acronym: str) -> str:
    """ARR -> 'ayarar' (how the letters sound) for matching ASR's spelled-out guesses."""
    return "".join(_LETTER.get(c, c) for c in acronym.lower())


def _score(cand: str, term: str) -> float:
    a, b = _key(cand), _key(term)
    if not a or not b:
        return 0.0
    best = SequenceMatcher(None, a, b).ratio()
    if term.isupper() and len(term) <= 5:
        best = max(best, SequenceMatcher(None, a, _spoken(term)).ratio())
    return best


def correct(text: str, glossary: str, threshold: float = 0.8) -> str:
    terms = [t.strip() for t in glossary.split(",") if t.strip()]
    if not terms or not text:
        return text
    tokens = re.findall(r"\S+", text)
    out, i = [], 0
    while i < len(tokens):
        best = None  # (score, n, term)
        for term in terms:
            n_term = len(term.split())
            for n in {n_term, n_term + 1, len(term) if term.isupper() else 0} - {0}:
                if i + n > len(tokens):
                    continue
                window = tokens[i:i + n]
                trail = re.search(r"[^\w']+$", window[-1])
                cand = " ".join(window)
                words = [_key(w) for w in window]
                if _key(cand) == _key(term):
                    s = 1.0
                elif n == 1 and words[0] in COMMON and not term.isupper():
                    continue
                elif _key(cand)[:1] != _key(term)[:1]:
                    continue
                else:
                    s = _score(cand, term)
                if s >= threshold and (best is None or s > best[0]):
                    best = (s, n, term + (trail.group(0) if trail else ""))
        if best:
            out.append(best[2]); i += best[1]
        else:
            out.append(tokens[i]); i += 1
    return " ".join(out)
