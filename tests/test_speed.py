"""Speed and accuracy features, tested without models or a GPU."""
import sys
import threading
import types

import numpy as np
import pytest
import soundfile as sf
import torch

from eval.accent_id import read_labels
from spasht import asr, config, models, pipeline, timing, tts, voice_clone, workspace


# ---- voice conversion ----
def fake_voice(tokens=250):
    return {"prompt_token": torch.arange(tokens)[None], "prompt_token_len": torch.tensor([tokens]),
            "prompt_feat": torch.zeros(1, 2 * tokens, 80), "prompt_feat_len": None, "embedding": torch.ones(1, 192)}


def test_example_is_shortened_but_the_fingerprint_is_not():
    full = fake_voice()
    short = voice_clone._shorten_example(full, 3)
    assert short["prompt_token"].shape == (1, 75) and short["prompt_token_len"].tolist() == [75]
    assert short["prompt_feat"].shape == (1, 150, 80)  # two mel frames per token
    assert short["embedding"] is full["embedding"]
    assert full["prompt_token"].shape == (1, 250)  # the original is untouched


def test_short_recordings_are_left_alone():
    voice = fake_voice(tokens=40)
    assert voice_clone._shorten_example(voice, 3) is voice


def test_analysing_a_voice_keeps_no_training_data(monkeypatch):
    """With gradients on, each analysed voice kept about 290 MB on the GPU."""
    weight = torch.nn.Parameter(torch.ones(1, 192))

    class FakeVC:
        ref_dict = None

        def set_target_voice(self, path):
            self.ref_dict = {**fake_voice(), "embedding": weight * 2}

    vc = FakeVC()
    monkeypatch.setattr(voice_clone, "_vc", lambda: vc)
    voice = voice_clone.prepare_voice("me.wav")
    assert voice["embedding"].grad_fn is None and not voice["embedding"].requires_grad
    assert vc.ref_dict is None  # the shared model doesn't hold on to anyone's voice


def test_analysing_an_accent_clip_keeps_no_training_data_and_happens_once(monkeypatch):
    weight = torch.nn.Parameter(torch.ones(1, 4))
    clip = next(a.clip for a in tts.accents.all_accents() if a.clip)
    calls = []

    class FakeEngine:
        t3 = torch.nn.Linear(2, 2).to(torch.float16)
        conds = None

        def prepare_conditionals(self, path, exaggeration):
            calls.append(path)
            self.conds = types.SimpleNamespace(t3=torch.nn.Module(), made=weight * 2)

    monkeypatch.setattr(tts, "_prepared", type(tts._prepared)())
    engine = FakeEngine()
    tts._use_clip("turbo", engine, clip)
    first = engine.conds
    engine.conds = None
    tts._use_clip("turbo", engine, clip)
    assert calls == [clip] and engine.conds is first and first.made.grad_fn is None


# ---- Whisper ----
def gpu(monkeypatch, platform="win32", available=True, gigabytes=4.0):
    monkeypatch.setattr(config, "WHISPER_DEVICE", "auto")
    monkeypatch.setattr(config, "WHISPER_COMPUTE", "auto")
    monkeypatch.setattr(config, "DEVICE", "auto")
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=gigabytes * 2**30))


@pytest.mark.parametrize("kw, expected", [
    ({}, ("cuda", "int8_float16")),
    ({"gigabytes": 2.0}, ("cpu", "int8")),      # too small to share with the voice model
    ({"available": False}, ("cpu", "int8")),
    ({"platform": "linux"}, ("cpu", "int8")),   # opt-in there: a missing library can stop the whole program
])
def test_whisper_uses_the_gpu_only_where_it_is_safe(monkeypatch, kw, expected):
    gpu(monkeypatch, **kw)
    assert asr._device_and_precision() == expected


def test_whisper_settings_can_be_chosen(monkeypatch):
    gpu(monkeypatch, platform="linux")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "cuda")
    assert asr._device_and_precision() == ("cuda", "int8_float16")
    gpu(monkeypatch)
    monkeypatch.setattr(config, "DEVICE", "cpu")  # SPASHT_DEVICE=cpu keeps everything off the GPU
    assert asr._device_and_precision() == ("cpu", "int8")


@pytest.fixture()
def loaded(monkeypatch):
    """Record which Whisper models are loaded; GPU loads fail if `fail` is set."""
    log = types.SimpleNamespace(models=[], fail=False)

    class FakeWhisper:
        def __init__(self, path, device, compute_type):
            log.models.append((path, device, compute_type))
            self.device = device

        def transcribe(self, *a, **k):
            if log.fail and self.device == "cuda":  # missing GPU libraries only fail on first use
                raise RuntimeError("Library cublas64_12.dll is not found")
            return iter(()), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(asr, "_download", lambda name: name)
    asr._load.cache_clear()
    yield log
    asr._load.cache_clear()


def test_auto_picks_the_larger_model_only_on_the_gpu(monkeypatch, loaded):
    gpu(monkeypatch)
    asr._load("auto")
    asr._load.cache_clear()
    gpu(monkeypatch, available=False)
    asr._load("auto")
    assert loaded.models == [("large-v3-turbo", "cuda", "int8_float16"), ("small.en", "cpu", "int8")]


def test_broken_gpu_falls_back_to_the_small_model_on_the_cpu(monkeypatch, loaded):
    gpu(monkeypatch)
    loaded.fail = True
    asr._load("auto")
    assert loaded.models[-1] == ("small.en", "cpu", "int8")


def test_both_automatic_models_are_pinned():
    for name in (asr.GPU_MODEL, asr.CPU_MODEL):
        assert len(models.WHISPER_REVISIONS[name]) == 40


# ---- pipeline ----
@pytest.fixture()
def recording(tmp_path):
    t = np.arange(48000) / 24000
    path = tmp_path / "me.wav"
    sf.write(path, 0.3 * np.sin(2 * np.pi * 130 * t), 24000)
    return str(path)


@pytest.fixture()
def fakes(monkeypatch):
    log = types.SimpleNamespace(spoken=[], first_clone=threading.Event(), second_spoken=threading.Event(), overlapped=None)

    def speak(plan, seconds, accent, gender):
        log.spoken.append(accent)
        if len(log.spoken) == 2:
            log.second_spoken.set()
        return workspace.write_wav(np.zeros(2400, dtype=np.float32), 24000), [(0.2, 0.9)]

    def clone(source, voice):
        if log.overlapped is None:  # while converting the first accent, the second should already be spoken
            log.overlapped = log.second_spoken.wait(5)
        return workspace.write_wav(np.zeros(2400, dtype=np.float32), 24000)

    monkeypatch.setattr(voice_clone, "prepare_voice", lambda p: {})
    monkeypatch.setattr(voice_clone, "clone", clone)
    monkeypatch.setattr(pipeline.asr, "transcribe_timed", lambda p: pipeline.asr.Heard("Hello there.", "whisper", None,
                        [timing.Word(" Hello", 0.2, 0.5), timing.Word(" there.", 0.55, 0.9)]))
    monkeypatch.setattr(tts, "synthesize_timed", speak)
    return log


def test_next_quick_accent_is_spoken_during_conversion(recording, fakes):
    items = list(pipeline.convert_many(recording, ["uk", "us"]))
    assert fakes.overlapped is True and [i[0] for i in items] == [None, "uk", "us"]
    workspace.remove(*(i[2] for i in items))


def test_real_speaker_accents_are_not_spoken_early(recording, fakes):
    stream = pipeline.convert_many(recording, ["uk", "ref:scottish"])
    next(stream), next(stream)
    assert "ref:scottish" not in fakes.spoken  # it would hold up the quick accent on the GPU
    stream.close()


def test_leaving_early_deletes_every_temporary_file(recording, fakes):
    before = set(workspace.root().iterdir())
    stream = pipeline.convert_many(recording, ["uk", "us", "au", "ie"])
    next(stream)
    result = next(stream)[2]
    stream.close()
    workspace.remove(result)
    assert set(workspace.root().iterdir()) == before


# ---- accent classifier ----
def test_accent_labels_ignore_settings():
    text = "'england' => 0\n'us' => 1\n================\n'starting_index' => 0\n"
    assert read_labels(text) == {0: "england", 1: "us"}
