"""Fast tests for transcript clean-up, Meaning Lock and glossary correction (no audio, no models).

    .venv/bin/python -m pytest -q tests
"""
import pytest

from spasht import glossary, meaning_lock, textnorm


# ---- tidy: Whisper artefacts ----
@pytest.mark.parametrize("raw, want", [
    ("Your order number is 48000 213 and", "Your order number is 48213 and"),
    ("invoice 12,000 500 today", "invoice 12500 today"),
    ("in 5 days�", "in 5 days"),
    ("we hired 2000 people", "we hired 2000 people"),            # nothing to merge
    ("between 3000 and 4000", "between 3000 and 4000"),
    ("version 1000 2.5", "version 1000 2.5"),                     # decimal follows: leave alone
])
def test_tidy(raw, want):
    assert textnorm.tidy(raw) == want


# ---- lock check: formatting differences are not misses ----
@pytest.mark.parametrize("term, heard", [
    ("48213", "your order number is forty eight thousand two hundred thirteen"),
    ("48213", "order number is 48,213 and"),
    ("5", "will reach you in five days."),
    ("$89", "the refund of eighty nine dollars"),
    ("$12,500", "the invoice is 12500 dollars"),
    ("25%", "with twenty five percent growth"),
    ("4.5%", "churn dropped from 4.5 percent"),
    ("Globex", "the migration for globex will finish"),
    ("Peak XV", "led by Peak XV and Lightspeed"),
])
def test_contains_matches_across_formats(term, heard):
    assert textnorm.contains(textnorm.normalize(heard), term)


@pytest.mark.parametrize("term, heard", [
    ("48213", "order number is 48231 and"),       # transposed digits: a real miss
    ("5", "will reach you in 15 days"),          # 5 inside 15 must not count
    ("$89", "the refund of $98"),
    ("Globex", "the migration for global will finish"),
])
def test_contains_catches_real_misses(term, heard):
    assert not textnorm.contains(textnorm.normalize(heard), term)


# ---- meaning lock: merged number is one protected term ----
def test_lock_sees_one_order_number():
    terms = [c for c, lbl in meaning_lock.highlight(textnorm.tidy("Your order number is 48000 213 and")) if lbl]
    assert terms == ["48213"]


def test_glossary_terms_always_protected():
    labels = dict((c, l) for c, l in meaning_lock.highlight("the figma file and Peak XV memo", "figma, Peak XV") if l)
    assert labels == {"figma": "GLOSSARY", "Peak XV": "GLOSSARY"}


# ---- glossary correction ----
@pytest.mark.parametrize("raw, gloss, want", [
    ("Priyanka from Zentrics will share the Kubernetis plan", "Priyanka, Zentrix, Kubernetes",
     "Priyanka from Zentrix will share the Kubernetes plan"),
    ("send the S O W to Venkatesh", "SOW, Venkatesh", "send the SOW to Venkatesh"),
    ("we are going to the market", "ARR, Acme", "we are going to the market"),   # no false fixes
    ("led by Peak 15 and Light speed.", "Peak XV, Lightspeed", "led by Peak 15 and Lightspeed."),
])
def test_glossary_correct(raw, gloss, want):
    assert glossary.correct(raw, gloss) == want
