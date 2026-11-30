"""The Spasht pipeline, end to end.

    audio ─► Whisper ─► glossary fix ─► Meaning Lock ─► accent render ─► voice clone ─► lock check
             (asr)      (glossary)      (meaning_lock)   (tts)            (voice_clone)  (verify: Whisper again)

Every UI or integration (Gradio app, CLI, later Zoom/Meet) calls `convert()`.
"""
import time
from dataclasses import dataclass, field
from enum import Enum

from spasht import accents, asr, config, glossary as gloss, meaning_lock, tts, verify, voice_clone


class VoiceSource(str, Enum):
    CLIP = "clip"        # clone from the input clip itself
    PROFILE = "profile"  # clone from the saved voice profile
    STOCK = "stock"      # no cloning, stock US/UK voice


@dataclass
class Options:
    accent: str = "us"            # an id from spasht.accents (e.g. "us", "uk", "ref:nigerian", "custom")
    base_voice: str = "Male"      # "Male" | "Female" — stock voice the accent is rendered in
    pace_wpm: int = 175
    voice: VoiceSource = VoiceSource.CLIP
    glossary: str = ""            # comma-separated names/terms to protect
    verify: bool = True           # run the Meaning Lock check on the output
    whisper_model: str | None = None  # None = config.WHISPER_MODEL
    custom_accent_clip: str | None = None  # for accent "custom": 10-20 s of someone speaking in that accent


@dataclass
class Result:
    raw_transcript: str
    transcript: str                                  # after glossary correction
    entities: list[tuple[str, str | None]]           # Meaning Lock highlight chunks
    output_audio: str
    voice_match: float | None = None                 # 0..1 vs the input speaker; None if not cloned
    lock_checks: list[tuple[str, bool]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    accent_name: str = ""

    @property
    def lock_ok(self) -> bool:
        return all(ok for _, ok in self.lock_checks)

    @property
    def missing_terms(self) -> list[str]:
        return [t for t, ok in self.lock_checks if not ok]


class PipelineError(ValueError):
    pass


def warm_up() -> None:
    asr.load()
    voice_clone._vc()
    voice_clone._ve()


def convert(audio_path: str, opts: Options = Options()) -> Result:
    if not audio_path:
        raise PipelineError("Record or upload a clip first.")
    try:
        accent = accents.get(opts.accent)
    except KeyError as e:
        raise PipelineError(str(e))
    if accent.id == accents.CUSTOM and not opts.custom_accent_clip:
        raise PipelineError("Upload a 10–20 second clip of the accent you want, or pick one from the list.")
    if opts.voice == VoiceSource.PROFILE and not config.PROFILE_PATH.exists():
        raise PipelineError("No voice profile saved yet. Save one, or clone from the clip instead.")

    timings: dict[str, float] = {}
    t = time.time()

    def lap(name: str) -> None:
        nonlocal t
        now = time.time()
        timings[name] = now - t
        t = now

    raw = asr.transcribe(audio_path, opts.glossary, model=opts.whisper_model)
    text = gloss.correct(raw, opts.glossary)
    lap("whisper")
    if not text:
        raise PipelineError("No speech detected in that clip.")

    entities = meaning_lock.highlight(text, opts.glossary)
    try:
        out = tts.synthesize(text, accent=accent.id, gender=opts.base_voice, rate_wpm=opts.pace_wpm,
                             custom_clip=opts.custom_accent_clip)
    except (RuntimeError, ValueError) as e:
        raise PipelineError(str(e))
    lap("accent")

    match = None
    if opts.voice != VoiceSource.STOCK:
        ref = str(config.PROFILE_PATH) if opts.voice == VoiceSource.PROFILE else audio_path
        out = voice_clone.clone(out, ref)
        lap("clone")
        match = voice_clone.voice_match(out, audio_path)

    checks = verify.check(text, out, opts.glossary, model=opts.whisper_model) if opts.verify else []
    if opts.verify:
        lap("lock_check")

    return Result(raw, text, entities, out, match, checks, timings, accent.name)


def convert_many(audio_path: str, accent_ids: list[str], clone_voice: bool = True):
    """Transcribe once, then yield (accent_id, accent_name, output_wav, text) for each accent as it finishes.

    The first item is (None, engine_used, None, fallback_note) so callers can show who did speech-to-text.

    The simple app's path: no glossary, no verification pass, so results arrive as fast as possible.
    """
    if not audio_path:
        raise PipelineError("Record your voice first.")
    if not accent_ids:
        raise PipelineError("Pick at least one accent.")
    text, engine, note = asr.transcribe_ex(audio_path)
    if not text:
        raise PipelineError("No speech detected. Try recording again, a little closer to the microphone.")
    yield None, engine, None, note  # first item: which speech-to-text engine heard the recording
    for aid in accent_ids:
        accent = accents.get(aid)
        try:
            out = tts.synthesize(text, accent=aid)
        except (RuntimeError, ValueError) as e:
            raise PipelineError(str(e))
        if clone_voice:
            out = voice_clone.clone(out, audio_path)
        yield aid, accent.name, out, text
