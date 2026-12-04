"""Live mode: phrase detection and the session loop, without a microphone or speech models."""
import sys
import threading
import time
import types

import numpy as np
import pytest

from spasht import config, live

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
    assert cloned == [({"speaker": "me"}, config.LIVE_VC_STEPS)] and s.status.voice == "Your voice"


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


# ---- phrases: less waiting, nothing lost ----
def test_nonstop_speech_is_cut_at_its_quietest_moment_and_nothing_is_lost():
    speech = np.concatenate([tone(3.4), tone(0.15, level=0.07), tone(3.0)])  # a dip that isn't a pause
    sig = np.concatenate([quiet(1), speech, quiet(1)])
    got = phrases(sig, max_phrase=4.0)
    assert 3.4 <= len(got[0]) / SR - 0.3 <= 3.6  # cut inside the dip (after the 0.3 s pre-roll)
    joined, start = np.concatenate(got), int(1.0 * SR)
    at = int(np.argmax(np.abs(joined) > 0.05))
    original = sig[start + int(np.argmax(np.abs(sig[start:]) > 0.05)):]
    n = len(speech) - FRAME
    assert np.array_equal(joined[at:at + n], original[:n])  # no samples missing or repeated at the cut


def test_short_word_left_after_a_cut_is_kept():
    """It used to be thrown away by the filter that ignores coughs."""
    sig = np.concatenate([quiet(1), tone(3.6), tone(0.06, level=0.07), tone(0.2), quiet(1)])
    got = phrases(sig, max_phrase=3.96)
    assert sum(len(p) for p in got) / SR > 3.8


def test_longer_phrases_need_a_shorter_pause():
    gap = quiet(0.35)
    assert len(phrases(np.concatenate([quiet(1), tone(1.0), gap, tone(1.0), quiet(1)]))) == 1
    assert len(phrases(np.concatenate([quiet(1), tone(3.5), gap, tone(1.0), quiet(1)]))) == 2


def test_already_talking_at_the_start_is_still_heard():
    assert phrases(np.concatenate([tone(2.0), quiet(1)])) != []


# ---- session ----
def fake_models(monkeypatch, transcribe):
    from spasht import asr, audio, tts, workspace
    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(audio, "prepare", lambda path: audio.Clean(path, path, 1.0, "Male"))
    monkeypatch.setattr(tts, "synthesize", lambda *a, **k: workspace.write_wav(np.zeros(8000, dtype=np.float32), SR))


def talk(count):
    return frames(np.concatenate([quiet(0.5)] + [np.concatenate([tone(0.6), quiet(0.8)]) for _ in range(count)]))


def test_next_phrase_is_converted_while_the_last_one_plays(monkeypatch):
    second_converted, overlapped, calls = threading.Event(), [], []

    def transcribe(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            second_converted.set()
        return "Hello."

    fake_models(monkeypatch, transcribe)
    sink = lambda x, sr: overlapped.append(second_converted.wait(5))  # "playing" until the second one is converted
    live.LiveSession("uk", source=talk(2), sink=sink).start().wait()
    assert overlapped[0] is True


def test_delay_includes_the_pause_that_ended_the_phrase(monkeypatch):
    fake_models(monkeypatch, lambda *a, **k: "Hello.")
    s = live.LiveSession("uk", source=talk(1), sink=lambda *a: None).start()
    s.wait()
    assert s.status.last_delay >= 0.45


def test_skipped_phrases_are_counted(monkeypatch):
    finished_talking = threading.Event()

    def source():
        yield from talk(9)
        finished_talking.set()

    fake_models(monkeypatch, lambda *a, **k: finished_talking.wait(10) and "Hello.")
    s = live.LiveSession("uk", source=source(), sink=lambda *a: None).start()
    s.wait()
    assert s.status.skipped >= 1 and s.status.skipped + s.status.phrases == 9


def test_speech_speeds_up_only_when_behind():
    s = live.LiveSession("uk")
    paces = []
    for seconds in (0.0, 1.0, 3.0):  # audio still waiting to be played
        s._busy_until = time.monotonic() + seconds
        paces.append(s._pace())
    assert paces[0] == 175 and paces[0] < paces[1] < paces[2] <= 175 * 1.25


def test_an_error_ends_every_thread(monkeypatch):
    fake_models(monkeypatch, lambda *a, **k: "Hello.")

    def broken(samples, sr):
        raise RuntimeError("Error opening OutputStream")

    s = live.LiveSession("uk", source=talk(3), sink=broken).start()
    began = time.monotonic()
    s.wait()
    assert time.monotonic() - began < 5 and not s.running and s.status.state == "error"


def test_voice_is_copied_from_all_speech_so_far(monkeypatch):
    """Each phrase is too short alone; together they're long enough."""
    from spasht import audio, voice_clone
    fake_models(monkeypatch, lambda *a, **k: "Hello.")
    lengths = []

    def prepare(path):
        import soundfile as sf
        lengths.append(sf.info(path).duration)
        return audio.Clean(path, path, 1.0, "Male")

    monkeypatch.setattr(audio, "prepare", prepare)
    monkeypatch.setattr(voice_clone, "prepare_voice", lambda sample: {"speaker": "me"})
    monkeypatch.setattr(voice_clone, "clone", lambda stock, v, steps=None: stock)
    s = live.LiveSession("uk", own_voice=True, source=talk(4), sink=lambda *a: None).start()
    s.wait()
    assert s.status.voice == "Your voice" and max(lengths) >= live.VOICE_FIRST


# ---- Whisper ----
def test_noise_is_never_turned_into_words(monkeypatch):
    from spasht import asr, workspace
    monkeypatch.setattr(asr, "_model", lambda *a: pytest.fail("Whisper was asked to transcribe noise"))
    path = workspace.write_wav(quiet(2.0, level=0.05), SR)
    try:
        assert asr.transcribe(path, engine="whisper", live=True) == ""
    finally:
        workspace.remove(path)


# ---- devices ----
MIC, CABLE_OUT = "Microphone (Realtek(R) Audio)", "CABLE Output (VB-Audio Virtual Cable)"
CABLE_IN = "CABLE Input (VB-Audio Virtual Cable)"


@pytest.fixture()
def windows_audio(monkeypatch):
    """VB-Cable is installed and Windows made it the default microphone. Every device is listed three times."""
    apis = ["MME", "Windows WASAPI", "Windows WDM-KS"]
    listed = []
    for api in range(3):
        for name, inputs, outputs in ((MIC, 2, 0), (CABLE_OUT, 2, 0), ("Speakers", 0, 2), (CABLE_IN, 0, 2)):
            listed.append({"name": name[:31] if api == 0 else name, "hostapi": api, "max_input_channels": inputs,
                           "max_output_channels": outputs, "default_samplerate": 48000.0})
    calls = []
    fake = types.SimpleNamespace(
        query_devices=lambda i=None, kind=None: listed if i is None else listed[i],
        query_hostapis=lambda i=None: ([{"name": n} for n in apis] if i is None
                                       else {"name": apis[i], "default_input_device": i * 4 + 1}),
        _terminate=lambda: calls.append("stop"), _initialize=lambda: calls.append("start"))
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    return calls


def test_each_windows_device_is_listed_once_with_its_full_name(windows_audio):
    assert live.devices() == {"inputs": [MIC], "outputs": ["Speakers", CABLE_IN], "virtual": [CABLE_IN]}
    assert live._device_index(CABLE_IN, "output") == 7  # the WASAPI one


def test_spasht_never_listens_to_the_virtual_cable(windows_audio):
    assert live._microphone(None) == 4  # the real microphone, although the cable is Windows' default
    with pytest.raises(ValueError, match="play Spasht's own voice"):
        live._microphone(CABLE_OUT)


def test_refresh_looks_for_new_devices(windows_audio):
    live.devices()
    assert windows_audio == []
    live.devices(refresh=True)
    assert windows_audio == ["stop", "start"]


def test_our_own_messages_are_shown_as_they_are():
    assert live.friendly(ValueError("Pick your real microphone.")) == "Pick your real microphone."
