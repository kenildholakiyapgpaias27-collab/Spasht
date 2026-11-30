"""Live mode: phrase detection and the session loop, without a microphone or speech models."""
import numpy as np
import pytest

from spasht import live

SR, FRAME = live.SR, live.FRAME


def tone(seconds, level=0.2, hz=220):
    t = np.arange(int(seconds * SR)) / SR
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def quiet(seconds, level=0.001):
    return (np.random.default_rng(0).standard_normal(int(seconds * SR)) * level).astype(np.float32)


def frames(signal):
    for i in range(0, len(signal) - FRAME + 1, FRAME):
        yield signal[i:i + FRAME]


def phrases(signal, **kw):
    seg = live.Segmenter(**kw)
    out = [p for f in frames(signal) if (p := seg.feed(f)) is not None]
    tail = seg.flush()
    return out + ([tail] if tail is not None else [])


def test_two_phrases_split_at_the_pause():
    sig = np.concatenate([quiet(1), tone(1.2), quiet(1), tone(2.0), quiet(1)])
    got = phrases(sig)
    assert len(got) == 2
    assert abs(len(got[0]) / SR - 1.65) < 0.25   # 0.3 s pre-roll + 1.2 s speech + ~0.15 s tail
    assert abs(len(got[1]) / SR - 2.45) < 0.25


def test_cough_is_ignored():
    sig = np.concatenate([quiet(1), tone(0.15), quiet(1), tone(1.0), quiet(1)])
    assert len(phrases(sig)) == 1


def test_short_breath_does_not_split_a_phrase():
    sig = np.concatenate([quiet(1), tone(1.0), quiet(0.3), tone(1.0), quiet(1)])
    assert len(phrases(sig)) == 1


def test_long_monologue_is_cut_without_losing_speech():
    sig = np.concatenate([quiet(0.5), tone(10.0), quiet(1)])
    got = phrases(sig, max_phrase=4.0)
    total = sum(len(p) for p in got) / SR
    assert len(got) >= 3 and total > 9.5


def test_steady_fan_noise_is_not_speech():
    sig = np.concatenate([quiet(2, level=0.02), quiet(2, level=0.02)])
    assert phrases(sig) == []


def test_session_converts_each_phrase_and_reports_delay(monkeypatch):
    import soundfile as sf

    from spasht import asr, audio, tts, voice_clone, workspace

    said = iter(["Hello Sarah.", "The invoice is ready."])
    monkeypatch.setattr(asr, "transcribe", lambda path, *a, **k: next(said))
    monkeypatch.setattr(audio, "prepare", lambda path: audio.Clean(path=path, voice_path=path, seconds=1.0, stock_voice="Female"))

    def fake_tts(text, accent, gender, **k):
        assert accent == "uk" and gender == "Female"
        return workspace.write_wav(np.zeros(8000, dtype=np.float32), 16000)
    monkeypatch.setattr(tts, "synthesize", fake_tts)
    monkeypatch.setattr(voice_clone, "clone", lambda *a: pytest.fail("own voice is off"))

    played = []
    sig = np.concatenate([quiet(0.5), tone(1.0), quiet(1), tone(1.0), quiet(1)])
    s = live.LiveSession("uk", source=frames(sig), sink=lambda x, sr: played.append((len(x), sr))).start()
    s.wait()
    assert s.status.phrases == 2 and len(played) == 2
    assert [t for t, _ in s.status.history] == ["Hello Sarah.", "The invoice is ready."]
    assert s.status.voice == "Stock female voice" and s.status.last_delay is not None


def test_own_voice_uses_prepared_voice(monkeypatch):
    from spasht import asr, audio, tts, voice_clone, workspace
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: "Hi there.")
    monkeypatch.setattr(audio, "prepare", lambda path: audio.Clean(path=path, voice_path=path, seconds=3.0, stock_voice="Male"))
    monkeypatch.setattr(tts, "synthesize", lambda *a, **k: workspace.write_wav(np.zeros(800, dtype=np.float32), 16000))
    monkeypatch.setattr(voice_clone, "prepare_voice", lambda sample: {"speaker": "me"})
    cloned = []
    monkeypatch.setattr(voice_clone, "clone", lambda stock, v, steps=None: cloned.append((v, steps)) or stock)
    sig = np.concatenate([quiet(0.5), tone(3.0), quiet(1)])
    s = live.LiveSession("us", own_voice=True, source=frames(sig), sink=lambda x, sr: None).start()
    s.wait()
    assert cloned == [({"speaker": "me"}, 4)] and s.status.voice == "Your voice"


def test_unknown_accent_fails_before_starting():
    with pytest.raises(KeyError):
        live.LiveSession("klingon", source=iter([]), sink=lambda *a: None).start()


def test_errors_are_shown_not_swallowed(monkeypatch):
    from spasht import asr, audio
    monkeypatch.setattr(audio, "prepare", lambda path: (_ for _ in ()).throw(audio.AudioError("x")))
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Error opening InputStream")))
    sig = np.concatenate([quiet(0.5), tone(1.0), quiet(1)])
    s = live.LiveSession("uk", source=frames(sig), sink=lambda *a: None).start()
    s.wait()
    assert s.status.state == "error" and "microphone" in s.status.error
