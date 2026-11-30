"""Accent catalog: every accent Spasht can speak in, and how each one is rendered.

Two engines:
- "system":    a native macOS English voice (US, UK, Australian, Irish, South African, Indian).
               Instant and very clear, but limited to accents macOS ships an English voice for.
- "reference": Chatterbox text-to-speech copies the accent of a short real-speaker clip.
               Covers any accent we have a clip for (accents/bank.json, from the EDACC corpus)
               plus a custom clip the user uploads (e.g. Saudi or Canadian English).

Either way, voice_clone.py then swaps the voice for the user's own, so the client hears
the user, speaking in the chosen accent.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BANK_DIR = Path(__file__).resolve().parent.parent / "accents"
CUSTOM = "custom"


@dataclass(frozen=True)
class Accent:
    id: str
    name: str
    region: str
    engine: str                      # "system" | "reference"
    voices: tuple[str, str] = ("", "")   # system engine: (male, female) macOS voice names
    clip: str = ""                   # reference engine: path to the accent clip
    about: str = ""                  # who the reference speaker is

    @property
    def label(self) -> str:
        return f"{self.region} · {self.name}"


# Native macOS English voices (tested: 2–8% word error rate when transcribed back).
SYSTEM = [
    Accent("us", "American", "North America", "system", ("Reed (English (US))", "Samantha")),
    Accent("uk", "British (RP)", "British Isles", "system", ("Daniel", "Shelley (English (UK))")),
    Accent("au", "Australian", "Oceania", "system", ("", "Karen")),
    Accent("ie", "Irish", "British Isles", "system", ("", "Moira")),
    Accent("za", "South African", "Africa", "system", ("", "Tessa")),
    Accent("in", "Indian", "South Asia", "system", ("Rishi", "Tara (English (India))")),
]

REGION_ORDER = ["North America", "British Isles", "Oceania", "Africa", "Caribbean", "South Asia", "Middle East",
                "Europe", "Latin America", "East & Southeast Asia", "Your own"]


@lru_cache(maxsize=1)
def _bank() -> tuple[Accent, ...]:
    path = BANK_DIR / "bank.json"
    if not path.exists():
        return ()
    out = []
    for slug, m in json.loads(path.read_text()).items():
        clip = BANK_DIR / f"{slug}.wav"
        if clip.exists():
            who = f"Real {m.get('gender', '')} speaker · {m.get('raw_accent', m['name'])} · {m.get('seconds', '?')}s clip".replace("  ", " ")
            out.append(Accent(f"ref:{slug}", m["name"], m["region"], "reference", clip=str(clip), about=who))
    return tuple(out)


def all_accents() -> list[Accent]:
    """System voices first where both exist (clearer), then the bank, then the custom slot."""
    items = SYSTEM + list(_bank()) + [Accent(CUSTOM, "Custom accent (upload a clip)", "Your own", "reference",
                                             about="Upload 10–20 s of anyone speaking English in the accent you want.")]
    return sorted(items, key=lambda a: (REGION_ORDER.index(a.region) if a.region in REGION_ORDER else 99, a.engine != "system", a.name))


def get(accent_id: str) -> Accent:
    for a in all_accents():
        if a.id == accent_id:
            return a
    # backwards compatibility: "US" / "UK" from older callers
    legacy = {"US": "us", "UK": "uk"}
    if accent_id in legacy:
        return get(legacy[accent_id])
    raise KeyError(f"Unknown accent '{accent_id}'")


def system_voice(a: Accent, gender: str) -> str:
    male, female = a.voices
    return (male if gender == "Male" else female) or female or male
