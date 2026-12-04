"""Results keep the speaker's timing: as long as the recording, with the same pauses. No models are loaded."""
import numpy as np
import pytest
import soundfile as sf

from spasht import accents, asr, pipeline, timing, tts, voice_clone, workspace
from spasht.timing import Phrase, Word

SR = 24000


def words(*items):
    return [Word(f" {t}", a, b) for t, a, b in items]


# ---- phrases ----
def test_phrases_split_where_the_speaker_paused():
    plan = timing.phrases(words(("Hello", 0.5, 0.8), ("my", 0.85, 1.0), ("name", 1.05, 1.3), ("is", 1.35, 1.5),
                                ("Kunal.", 1.55, 2.0), ("I", 3.0, 3.1), ("work", 3.15, 3.4), ("here.", 3.45, 3.8)))
    assert plan == [Phrase("Hello my name is Kunal.", 0.5, 2.0), Phrase("I work here.", 3.0, 3.8)]


def test_sentence_end_needs_only_a_short_pause():
    plan = timing.phrases(words(("We", 0, 0.2), ("are", 0.25, 0.4), ("done.", 0.45, 0.8),
                                ("Let", 1.0, 1.2), ("us", 1.25, 1.4), ("start.", 1.45, 1.9)))
    assert [p.text for p in plan] == ["We are done.", "Let us start."]


def test_very_short_phrases_join_a_close_neighbour():
    plan = timing.phrases(words(("So", 0, 0.3), ("we", 0.9, 1.0), ("start", 1.05, 1.3), ("now.", 1.35, 1.7)))
    assert [p.text for p in plan] == ["So we start now."]


def test_a_lone_word_after_a_long_pause_stays_where_it_was_said():
    plan = timing.phrases(words(("We", 0, 0.2), ("start", 0.25, 0.5), ("now.", 0.55, 0.9), ("Thanks.", 5.0, 5.4)))
    assert plan[-1] == Phrase("Thanks.", 5.0, 5.4)


def test_long_nonstop_speech_is_split():
    plan = timing.phrases([Word(" word", i * 0.3, i * 0.3 + 0.25) for i in range(100)])  # 30 s with no pause
    assert len(plan) >= 3 and all(p.end - p.start <= timing.MAX_PHRASE * 1.5 for p in plan)


def test_phrases_are_trimmed_to_where_there_is_sound():
    y = np.zeros(4 * SR, dtype=np.float32)
    y[int(1.5 * SR):int(2.5 * SR)] = 0.3 * np.sin(np.arange(SR) / 5)
    (p,) = timing.fit_to_speech([Phrase("Hi there.", 0.5, 2.5)], y, SR)  # Whisper started it 1 s too early
    assert abs(p.start - 1.45) < 0.06 and abs(p.end - 2.5) < 0.06


def test_text_without_word_times_is_shared_out_by_length():
    plan = timing.spread("Hi. This sentence is longer.", 1.0, 4.0)
    assert plan[0].start == 1.0 and plan[-1].end == pytest.approx(4.0)
    assert plan[1].end - plan[1].start > 3 * (plan[0].end - plan[0].start)


# ---- speaking to fit ----
def voice(seconds_per_phrase):
    """A pretend voice: each phrase lasts `seconds_per_phrase` at normal pace, less when faster."""
    asked = []

    def speak(text, pace):
        asked.append(pace)
        n = int(SR * seconds_per_phrase / pace)
        return (0.3 * np.sin(np.arange(n) / 4)).astype(np.float32), SR
    return speak, asked


def test_result_is_as_long_as_the_recording_with_the_same_pauses():
    plan = [Phrase("One two three.", 1.0, 3.0), Phrase("Four five six.", 5.0, 7.0)]
    speak, asked = voice(1.2)  # the voice is faster than this speaker
    y, sr, spans = timing.render(plan, 9.0, speak)
    assert len(y) == 9 * sr
    assert asked[1] < 1  # it was asked to slow down
    for (a, b), p in zip(spans, plan):
        assert abs(a - p.start) < 0.02 and abs(b - p.end) < 0.25
    assert np.abs(y[:int(0.9 * sr)]).max() == 0 and np.abs(y[int(3.3 * sr):int(4.9 * sr)]).max() == 0


def test_voices_without_a_speed_setting_are_stretched():
    plan = [Phrase("Hello there, everyone.", 0.5, 2.5)]
    speak, asked = voice(1.6)
    y, sr, ((a, b),) = timing.render(plan, 3.0, speak, can_pace=False)
    assert asked == [1.0] and len(y) == 3 * sr and b - a > 1.9


def test_phrases_never_overlap_and_the_length_stays_exact():
    plan = [Phrase(f"Phrase {i}.", i * 1.0, i * 1.0 + 0.8) for i in range(5)]
    speak, _ = voice(3.0)  # far too slow: everything must be squeezed in
    y, sr, spans = timing.render(plan, 5.0, speak)
    assert len(y) == 5 * sr
    assert all(b <= c + 1e-6 for (_, b), (c, _) in zip(spans, spans[1:]))


def test_stretching_keeps_its_promise():
    y = (0.3 * np.sin(np.arange(2 * SR) / 4)).astype(np.float32)
    for speed in (0.75, 1.3, 2.5):
        assert abs(len(timing.stretch(y, SR, speed)) / SR - 2 / speed) < 0.03


def test_finish_matches_length_and_silences_the_pauses():
    noisy = np.full(int(4.3 * SR), 0.2, dtype=np.float32)  # voice conversion can add a little sound everywhere
    y = timing.finish(noisy, SR, [(1.0, 2.0)], 4.0)
    assert len(y) == 4 * SR
    assert np.abs(y[:int(0.9 * SR)]).max() == 0 and np.abs(y[int(2.1 * SR):]).max() == 0
    assert y[int(1.5 * SR)] == pytest.approx(0.2)


# ---- the whole conversion, with pretend models ----
@pytest.mark.parametrize("seconds", [6.0, 30.0])
def test_converted_clip_is_exactly_as_long_as_the_recording(tmp_path, monkeypatch, seconds):
    t = np.arange(int(seconds * SR)) / SR
    talk = ((t % 3) < 2).astype(np.float32) * 0.3 * np.sin(2 * np.pi * 140 * t)  # 2 s talking, 1 s pause
    path = tmp_path / "me.wav"
    sf.write(path, talk, SR)
    heard = [Word(f" w{i}", s + k * 0.4, s + k * 0.4 + 0.3) for i, s in enumerate(np.arange(0, seconds - 1, 3)) for k in range(5)]
    monkeypatch.setattr(asr, "transcribe_timed", lambda p: asr.Heard("words", "whisper", None, heard))
    monkeypatch.setattr(tts, "_piper_samples", lambda text, v, wpm: (np.full(int(SR * 1.5 * 175 / wpm), 0.1, np.float32), SR))
    monkeypatch.setattr(voice_clone, "prepare_voice", lambda p: {})
    monkeypatch.setattr(voice_clone, "clone", lambda src, v: workspace.write_wav(sf.read(src)[0][:-500], SR))  # a bit short
    items = list(pipeline.convert_many(str(path), ["uk", "us"]))
    for _, _, out, _ in items[1:]:
        y, sr = sf.read(out)
        assert len(y) / sr == pytest.approx(seconds, abs=1 / sr)
        assert np.abs(y[int(2.3 * sr):int(2.9 * sr)]).max() == 0  # the speaker's first pause is kept
        workspace.remove(out)


def test_no_word_times_still_gives_the_full_length(tmp_path, monkeypatch):
    """Wispr Flow returns text only."""
    t = np.arange(int(8 * SR)) / SR
    path = tmp_path / "me.wav"
    sf.write(path, ((t > 1) & (t < 7)) * 0.3 * np.sin(2 * np.pi * 140 * t), SR)
    monkeypatch.setattr(asr, "transcribe_timed", lambda p: asr.Heard("Hello there. How are you today?", "wispr", None))
    monkeypatch.setattr(tts, "_piper_samples", lambda text, v, wpm: (np.full(SR, 0.1, np.float32), SR))
    (_, _, out, _), = list(pipeline.convert_many(str(path), ["uk"], clone_voice=False))[1:]
    y, sr = sf.read(out)
    assert len(y) / sr == pytest.approx(8.0, abs=1 / sr) and np.abs(y[:int(0.9 * sr)]).max() == 0
    workspace.remove(out)


def test_real_speaker_accents_keep_the_timing_too(monkeypatch):
    monkeypatch.setattr(tts, "_tts", lambda *a: ("turbo", object()))
    monkeypatch.setattr(tts, "_use_clip", lambda *a: None)
    monkeypatch.setattr(tts, "_reference_samples", lambda text, name, model: (np.full(SR, 0.1, np.float32), SR))
    path, spans = tts.synthesize_timed([Phrase("Hello there.", 1.0, 2.5)], 4.0, accent="ref:scottish")
    y, sr = sf.read(path)
    workspace.remove(path)
    assert len(y) == 4 * sr and spans[0][0] == pytest.approx(1.0) and spans[0][1] > 2.2
    assert accents.get("ref:scottish").engine == "reference"
