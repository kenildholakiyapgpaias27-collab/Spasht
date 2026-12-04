"""The Spasht pipeline, end to end.

    audio ─► Whisper ─► glossary fix ─► Meaning Lock ─► accent render ─► voice clone ─► lock check
             (asr)      (glossary)      (meaning_lock)   (tts)            (voice_clone)  (verify: Whisper again)

Every UI or integration (Gradio app, CLI, later Zoom/Meet) calls `convert()`.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum

from spasht import (accents, asr, audio, config, glossary as gloss, meaning_lock, models, timing, tts, verify,
                    voice_clone, workspace)

log = logging.getLogger("spasht.pipeline")


class VoiceSource(str, Enum):
    CLIP = "clip"        # clone from the input clip itself
    PROFILE = "profile"  # clone from the saved voice profile
    STOCK = "stock"      # no cloning, stock US/UK voice


@dataclass
class Options:
    accent: str = "us"            # an id from spasht.accents (e.g. "us", "uk", "ref:nigerian", "custom")
    base_voice: str = "Male"      # "Male" | "Female" — stock voice the accent is rendered in
    pace_wpm: "int | None" = None  # None: keep the speaker's own timing and pauses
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


def rehearse() -> None:
    """Run one short conversion and throw it away. The first use of each step is slow (code is compiled and
    the GPU is set up), so doing this at startup means the user's first conversion isn't."""
    made: list[str] = []
    try:
        made.append(tts.synthesize("Hello, this is a short test to get everything ready.", "uk"))
        clean = audio.prepare(made[0])
        made += [clean.path, clean.voice_path]
        asr.transcribe(clean.path, engine="whisper")
        made.append(voice_clone.clone(made[0], voice_clone.prepare_voice(clean.voice_path)))
    finally:
        workspace.remove(*made)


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

    heard = asr.transcribe_timed(audio_path, opts.glossary, model=opts.whisper_model)
    raw = heard.text
    text = gloss.correct(raw, opts.glossary)
    lap("whisper")
    if not text:
        raise PipelineError("No speech detected in that clip.")

    entities = meaning_lock.highlight(text, opts.glossary)
    spans, seconds = None, None
    try:
        if opts.pace_wpm:  # a fixed pace was asked for: the result's length follows the text, not the speaker
            out = tts.synthesize(text, accent=accent.id, gender=opts.base_voice, rate_wpm=opts.pace_wpm,
                                 custom_clip=opts.custom_accent_clip)
        else:
            samples, sr = audio.decode(audio_path), audio.SR
            seconds = len(samples) / sr
            plan = [timing.Phrase(gloss.correct(p.text, opts.glossary), p.start, p.end)
                    for p in _plan(heard, samples, sr)]
            out, spans = tts.synthesize_timed(plan, seconds, accent=accent.id, gender=opts.base_voice,
                                              custom_clip=opts.custom_accent_clip)
    except (RuntimeError, ValueError, audio.AudioError) as e:
        raise PipelineError(str(e))
    lap("accent")

    match = None
    if opts.voice != VoiceSource.STOCK:
        ref = str(config.PROFILE_PATH) if opts.voice == VoiceSource.PROFILE else audio_path
        stock, out = out, voice_clone.clone(out, ref)
        workspace.remove(stock)
        lap("clone")
    if spans is not None:
        out = _finish(out, spans, seconds)
        match = voice_clone.voice_match(out, audio_path)

    checks = verify.check(text, out, opts.glossary, model=opts.whisper_model) if opts.verify else []
    if opts.verify:
        lap("lock_check")

    return Result(raw, text, entities, out, match, checks, timings, accent.name)


def _plan(heard: "asr.Heard", samples, sr: int) -> "list[timing.Phrase]":
    """The phrases to say and when, from Whisper's word times (or, without them, the speech's start and end)."""
    plan = timing.fit_to_speech(timing.phrases(heard.words), samples, sr) if heard.words else []
    if not plan and heard.text:
        plan = timing.spread(heard.text, *timing.speech_bounds(samples, sr))
    return plan


def _finish(path: str, spans: list, seconds: float) -> str:
    """Make a converted clip exactly as long as the recording, silent where the speaker was silent."""
    import soundfile as sf
    samples, sr = sf.read(path, dtype="float32", always_2d=False)
    out = workspace.write_wav(timing.finish(samples, sr, spans, seconds), sr)
    workspace.remove(path)
    return out


def convert_many(audio_path: str, accent_ids: list[str], clone_voice: bool = True):
    """Transcribe once, then yield (accent_id, accent_name, output_wav, text) for each accent as it finishes.

    The first item is (None, engine_used, None, fallback_note) so callers can show who did speech-to-text.
    If an accent fails, its item is (accent_id, accent_name, None, reason) and the others still run.

    The simple app's path: no glossary, no verification pass, so results arrive as fast as possible.
    The speaker is analysed once, while the words are being transcribed. Quick accents are spoken on the CPU
    while the GPU converts the one before, so neither waits for the other.
    Every result is as long as the recording: each phrase is said when the speaker said it (see timing.py).
    """
    if not audio_path:
        raise PipelineError("Record your voice first.")
    if not accent_ids:
        raise PipelineError("Pick at least one accent.")
    try:
        chosen = [accents.get(aid) for aid in dict.fromkeys(accent_ids)]
    except KeyError as e:
        raise PipelineError(str(e.args[0])) from e
    try:
        clean = audio.prepare(audio_path)
    except audio.AudioError as e:
        raise PipelineError(str(e)) from e

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spasht-voice")
    speakers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spasht-tts")
    early: dict = {}  # accent id -> stock speech being made ahead of time
    try:
        voice = pool.submit(voice_clone.prepare_voice, clean.voice_path) if clone_voice else None
        heard = asr.transcribe_timed(clean.path)
        text = heard.text
        if not text:
            raise PipelineError("No speech detected. Try recording again, a little closer to the microphone.")
        yield None, heard.engine, None, heard.note  # first item: which speech-to-text engine heard the recording
        plan = _plan(heard, audio.decode(clean.path), audio.SR)

        def say(accent):
            return tts.synthesize_timed(plan, clean.seconds, accent=accent.id, gender=clean.stock_voice)

        for accent in chosen:  # real-speaker accents also need the GPU, so making them early would only get in the way
            if accent.engine == "system":
                early[accent.id] = speakers.submit(say, accent)
        for accent in chosen:
            stock = None
            try:
                stock, spans = early.pop(accent.id).result() if accent.id in early else say(accent)
                out = voice_clone.clone(stock, voice.result()) if voice else stock
                out = _finish(out, spans, clean.seconds)  # also deletes the unfinished clip
            except (RuntimeError, ValueError, OSError) as e:
                log.exception("Accent %s failed", accent.id)
                reason = str(e) if isinstance(e, models.ModelUnavailable) else "This accent could not be made."
                yield accent.id, accent.name, None, reason
                continue
            finally:
                if voice:
                    workspace.remove(stock)
            yield accent.id, accent.name, out, text
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        speakers.shutdown(wait=True, cancel_futures=True)
        for f in early.values():  # the user left before these were used
            if not f.cancelled() and f.exception() is None:
                workspace.remove(f.result()[0])
        workspace.remove(clean.path, clean.voice_path)
