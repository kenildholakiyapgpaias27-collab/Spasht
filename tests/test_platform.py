"""Cross-platform behaviour: setup choices, quick accents without macOS tools, audio checks and temp files.

The last test speaks every quick accent with the real models (about 340 MB). CI runs it on each OS:
    SPASHT_MODEL_TESTS=1 python -m pytest -q tests/test_platform.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import run
from spasht import accents, audio, config, models, pipeline, timing, tts, voice_clone, workspace

ROOT = Path(__file__).resolve().parent.parent


# ---- setup ----
@pytest.mark.parametrize("system, machine, version", [
    ("Windows", "AMD64", (3, 10)), ("Linux", "x86_64", (3, 12)), ("Linux", "aarch64", (3, 11)),
    ("Darwin", "arm64", (3, 12)),
])
def test_supported_computers(system, machine, version):
    assert run.problem(system, machine, version) is None


@pytest.mark.parametrize("system, machine, version, says", [
    ("Windows", "AMD64", (3, 14), "py -3.12"), ("Linux", "x86_64", (3, 9), "python3"),
    ("Darwin", "x86_64", (3, 12), "Intel"), ("Windows", "ARM64", (3, 12), "ARM"),
])
def test_unsupported_computers_get_a_clear_reason(system, machine, version, says):
    assert says in run.problem(system, machine, version)


def test_pytorch_build_matches_the_computer():
    assert run.torch_args("Windows", "AMD64", True)[-1].endswith("/cu124")
    assert run.torch_args("Windows", "AMD64", False) is None
    assert run.torch_args("Linux", "x86_64", False)[-1].endswith("/cpu")
    assert run.torch_args("Linux", "x86_64", True) is None
    assert run.torch_args("Linux", "aarch64", False) is None
    assert run.torch_args("Darwin", "arm64", False) is None


def test_setup_updates_pip_before_anything_else(tmp_path, monkeypatch):
    """Python 3.10's own pip can't install from PyTorch's site."""
    calls = []
    monkeypatch.setattr(run.venv.EnvBuilder, "create", lambda self, folder: Path(folder).mkdir())
    monkeypatch.setattr(run, "has_nvidia", lambda: False)
    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    run.setup(tmp_path / "venv", False)
    assert calls[0][-2:] == ["--upgrade", "pip>=24.1"] and "-r" in calls[-1]


def test_run_py_parses_on_old_python():
    """run.py must get far enough on any Python 3 to say which version is needed."""
    import ast
    ast.parse((ROOT / "run.py").read_text(encoding="utf-8"), feature_version=(3, 7))


# ---- quick accents ----
def test_every_quick_accent_has_a_cross_platform_voice():
    for a in accents.SYSTEM:
        assert a.piper, a.id
        for gender in ("Male", "Female"):
            assert accents.piper_voice(a, gender).model.endswith(".onnx")


def test_quick_accents_do_not_need_macos_tools(monkeypatch):
    monkeypatch.setattr(config, "QUICK_ENGINE", "say")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tts, "_say", lambda *a: pytest.fail("macOS `say` used on Linux"))
    monkeypatch.setattr(tts, "_piper", lambda text, voice, rate: f"{voice.model}|{voice.speaker}")
    assert "p245" in tts.synthesize("Hello.", "ie", "Male")


def test_say_never_reads_text_as_an_option(monkeypatch):
    calls = []
    monkeypatch.setattr(tts.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    workspace.remove(tts._say("-f /etc/passwd", "Daniel", 175))
    assert "-f /etc/passwd" not in calls[0][0] and calls[0][1]["input"] == b"-f /etc/passwd"


def test_accent_bank_loads():
    assert len([a for a in accents.all_accents() if a.engine == "reference" and a.clip]) == 27


def test_long_sentences_never_split_inside_a_word():
    text = " ".join(f"word{i}" for i in range(120)) + "."
    pieces = tts._sentences(text)
    assert all(len(p) <= 220 for p in pieces) and " ".join(pieces) == text


def test_pytorch_loads_before_whisper_engine():
    """The other order crashes Windows PCs with an NVIDIA GPU (two different cudnn64_9.dll files)."""
    code = ("import sys, types\n"
            "from spasht import asr\n"
            "class Stop(Exception): pass\n"
            "class Watch:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'ctranslate2':\n"
            "            print('torch' in sys.modules); raise Stop\n"
            "sys.meta_path.insert(0, Watch())\n"
            "try: asr._load('small.en')\n"
            "except Stop: pass\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.stdout.strip().splitlines()[-1:] == ["True"], out.stderr[-500:]


# ---- recordings ----
def tone(path, seconds, hz=120.0, sr=44100, level=0.3):
    t = np.arange(int(seconds * sr)) / sr
    y = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6)) * level
    sf.write(path, np.stack([y, y], axis=1), sr)
    return str(path)


@pytest.mark.parametrize("hz, stock", [(110.0, "Male"), (220.0, "Female")])
def test_recording_is_cleaned_and_matched_to_a_stock_voice(tmp_path, hz, stock):
    clean = audio.prepare(tone(tmp_path / "a b é.wav", 3, hz))  # spaces and accents in the name
    try:
        info = sf.info(clean.path)
        assert (info.samplerate, info.channels) == (audio.SR, 1) and abs(clean.seconds - 3) < 0.1
        assert clean.stock_voice == stock
    finally:
        workspace.remove(clean.path, clean.voice_path)


def test_bad_recordings_are_rejected(tmp_path, monkeypatch):
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"this is not audio" * 50)
    with pytest.raises(audio.AudioError, match="could not be read"):
        audio.prepare(str(junk))
    with pytest.raises(audio.AudioError, match="too short"):
        audio.prepare(tone(tmp_path / "short.wav", 0.2))
    with pytest.raises(audio.AudioError, match="silent"):
        audio.prepare(tone(tmp_path / "quiet.wav", 2, level=0.0))
    monkeypatch.setattr(config, "MAX_SECONDS", 2.0)
    with pytest.raises(audio.AudioError, match="too long"):
        audio.prepare(tone(tmp_path / "long.wav", 5))


def test_temp_files_are_private_and_removed(tmp_path):
    mine, outside = workspace.new_path(), tmp_path / "keep.wav"
    outside.write_bytes(b"x")
    workspace.remove(mine, str(outside))
    assert not os.path.exists(mine) and outside.exists()
    old, new = workspace.new_path(), workspace.new_path()
    os.utime(old, (time.time() - 7200,) * 2)
    workspace.sweep(3600)
    assert not os.path.exists(old) and os.path.exists(new)
    workspace.remove(new)


def test_one_failed_accent_does_not_stop_the_rest(tmp_path, monkeypatch):
    analysed = []
    monkeypatch.setattr(voice_clone, "prepare_voice", lambda p: analysed.append(p) or {})
    monkeypatch.setattr(voice_clone, "clone", lambda src, voice: workspace.write_wav(np.zeros(2400, dtype=np.float32), 24000))
    monkeypatch.setattr(pipeline.asr, "transcribe_timed", lambda p: pipeline.asr.Heard("Hello there.", "whisper", None,
                        [timing.Word(" Hello", 0.2, 0.5), timing.Word(" there.", 0.55, 0.9)]))

    def speak(plan, seconds, accent, gender):
        if accent == "ie":
            raise models.ModelUnavailable("No internet.")
        return workspace.write_wav(np.zeros(2400, dtype=np.float32), 24000), [(0.2, 0.9)]

    monkeypatch.setattr(tts, "synthesize_timed", speak)
    items = list(pipeline.convert_many(tone(tmp_path / "v.wav", 2), ["uk", "ie", "us", "uk"]))
    assert [i[0] for i in items] == [None, "uk", "ie", "us"]  # duplicates are dropped
    assert items[2][2:] == (None, "No internet.") and items[3][2]
    assert len(analysed) == 1  # the speaker is analysed once, not once per accent
    workspace.remove(*(i[2] for i in items))


# ---- real speech on this OS ----
@pytest.mark.skipif(os.getenv("SPASHT_MODEL_TESTS") != "1", reason="downloads models; set SPASHT_MODEL_TESTS=1")
@pytest.mark.parametrize("accent", [a.id for a in accents.SYSTEM])
@pytest.mark.parametrize("gender", ["Male", "Female"])
def test_real_quick_accent(accent, gender):
    out = tts.synthesize("Hello, thanks for joining the call today.", accent, gender)
    samples, sr = sf.read(out)
    workspace.remove(out)
    assert 1.0 < len(samples) / sr < 8.0 and np.abs(samples).max() > 0.1
