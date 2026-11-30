"""Accent catalog: every accent Spasht can speak in, and how each one is rendered.

Two engines:
- "system":    a quick voice (US, UK, Australian, Irish, South African, Indian). By default a Piper
               voice, which is the same on Windows, macOS and Linux; on macOS the built-in voices
               can be used instead (SPASHT_QUICK_ENGINE=say).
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
class PiperVoiceId:
    model: str                       # path inside rhasspy/piper-voices
    gender: str                      # "Male" | "Female"
    speaker: str = ""                # for multi-speaker models: the speaker's name


@dataclass(frozen=True)
class Accent:
    id: str
    name: str
    region: str
    engine: str                      # "system" | "reference"
    voices: tuple[str, str] = ("", "")   # system engine: (male, female) macOS voice names
    piper: tuple[PiperVoiceId, ...] = ()  # system engine: cross-platform voices
    clip: str = ""                   # reference engine: path to the accent clip
    about: str = ""                  # who the reference speaker is

    @property
    def label(self) -> str:
        return f"{self.region} · {self.name}"


VCTK = "en/en_GB/vctk/medium/en_GB-vctk-medium.onnx"
CORI = "en/en_GB/cori/medium/en_GB-cori-medium.onnx"
JOHN = "en/en_US/john/medium/en_US-john-medium.onnx"
KRISTIN = "en/en_US/kristin/medium/en_US-kristin-medium.onnx"


def _vctk(speaker: str, gender: str) -> PiperVoiceId:
    return PiperVoiceId(VCTK, gender, speaker)


# voices: native macOS voices (tested: 2-8% word error rate when transcribed back).
# piper: each VCTK speaker's accent and region comes from the corpus's own speaker data.
# American has its own models because the VCTK model pronounces everything from British (RP) phonemes.
SYSTEM = [
    Accent("us", "American", "North America", "system", ("Reed (English (US))", "Samantha"),
           (PiperVoiceId(JOHN, "Male"), PiperVoiceId(KRISTIN, "Female"))),
    Accent("uk", "British (RP)", "British Isles", "system", ("Daniel", "Shelley (English (UK))"),
           (_vctk("p226", "Male"), PiperVoiceId(CORI, "Female"))),               # p226: Surrey
    Accent("au", "Australian", "Oceania", "system", ("", "Karen"),
           (_vctk("p326", "Male"),)),                                            # Sydney; no Australian woman in VCTK
    Accent("ie", "Irish", "British Isles", "system", ("", "Moira"),
           (_vctk("p245", "Male"), _vctk("p266", "Female"))),                    # Dublin; Athlone
    Accent("za", "South African", "Africa", "system", ("", "Tessa"),
           (_vctk("p347", "Male"), _vctk("p314", "Female"))),                    # Johannesburg; Cape Town
    Accent("in", "Indian", "South Asia", "system", ("Rishi", "Tara (English (India))"),
           (_vctk("p251", "Male"), _vctk("p248", "Female"))),
]

REGION_ORDER = ["North America", "British Isles", "Oceania", "Africa", "Caribbean", "South Asia", "Middle East",
                "Europe", "Latin America", "East & Southeast Asia", "Your own"]


@lru_cache(maxsize=1)
def _bank() -> tuple[Accent, ...]:
    path = BANK_DIR / "bank.json"
    if not path.exists():
        return ()
    out = []
    for slug, m in json.loads(path.read_text(encoding="utf-8")).items():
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


def piper_voice(a: Accent, gender: str) -> PiperVoiceId:
    """The Piper voice of that gender, or the accent's other voice if it only has one."""
    return next((v for v in a.piper if v.gender == gender), a.piper[0])
