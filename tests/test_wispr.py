"""Wispr Flow adapter tests against a local mock that follows api-docs.wisprflow.ai (no network, no key).

    .venv/bin/python -m pytest -q tests/test_wispr.py
"""
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import soundfile as sf

from spasht import asr, asr_wispr, config

KEY = "fl-test-key"


class MockWispr(BaseHTTPRequestHandler):
    script: list = []          # queue of (status, body) responses for POST /api
    seen: list = []            # requests received

    def log_message(self, *a):  # keep test output quiet
        pass

    def _send(self, status, body):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.endswith("/warmup_dash") and self.headers.get("Authorization") == f"Bearer {KEY}":
            return self._send(200, {"status": "warmed"})
        self._send(401, {"detail": "bad key"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockWispr.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self._send(401, {"detail": "Invalid token"})
        status, resp = MockWispr.script.pop(0) if MockWispr.script else (200, None)
        if resp is None:
            resp = {"id": "x", "text": "Hello, my name is Kunal.", "detected_language": "en",
                    "total_time": 432, "generated_tokens": 9}
        self._send(status, resp)


@pytest.fixture()
def wispr(monkeypatch, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), MockWispr)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    MockWispr.script, MockWispr.seen = [], []
    monkeypatch.setenv("WISPR_API_KEY", KEY)
    monkeypatch.setattr(config, "WISPR_BASE_URL", f"http://127.0.0.1:{server.server_port}/api/v1/dash")
    monkeypatch.setattr(config, "WISPR_USAGE_FILE", tmp_path / "usage.json")
    monkeypatch.setattr(config, "WISPR_DAILY_MINUTES", 60.0)
    monkeypatch.setattr(config, "ASR_ENGINE", "wispr")
    monkeypatch.setattr(asr_wispr.time, "sleep", lambda s: None)
    monkeypatch.setattr(asr, "_whisper", lambda *a, **k: "LOCAL WHISPER TEXT")  # stand-in for the local model
    yield MockWispr
    server.shutdown()


@pytest.fixture()
def clip(tmp_path):
    """3 s, 44.1 kHz stereo file: the adapter must turn it into 16 kHz mono 16-bit WAV."""
    t = np.linspace(0, 3, 3 * 44100, endpoint=False)
    y = 0.2 * np.sin(2 * np.pi * 220 * t)
    path = tmp_path / "clip.wav"
    sf.write(path, np.stack([y, y], axis=1), 44100)
    return str(path)


def test_request_matches_docs(wispr, clip):
    text, engine, note = asr.transcribe_ex(clip, "Kunal, Masters' Union")
    assert (text, engine, note) == ("Hello, my name is Kunal.", "wispr", None)
    req = wispr.seen[0]
    assert req["path"] == "/api/v1/dash/api"
    assert req["auth"] == f"Bearer {KEY}"
    assert req["body"]["language"] == ["en"]
    assert req["body"]["context"]["dictionary_context"] == ["Kunal", "Masters' Union"]
    audio, sr = sf.read(io.BytesIO(base64.b64decode(req["body"]["audio"])))
    info = sf.info(io.BytesIO(base64.b64decode(req["body"]["audio"])))
    assert sr == 16000 and audio.ndim == 1 and info.subtype == "PCM_16"
    assert abs(len(audio) / sr - 3.0) < 0.01


def test_no_glossary_sends_no_context(wispr, clip):
    asr.transcribe_ex(clip)
    assert "context" not in wispr.seen[0]["body"]


def test_bad_key_falls_back_to_whisper(wispr, clip, monkeypatch):
    monkeypatch.setenv("WISPR_API_KEY", "fl-wrong")
    text, engine, note = asr.transcribe_ex(clip)
    assert (text, engine) == ("LOCAL WHISPER TEXT", "whisper")
    assert "401" in note and len(wispr.seen) == 1  # 401 is not retried


def test_missing_key_falls_back_without_calling(wispr, clip, monkeypatch):
    monkeypatch.delenv("WISPR_API_KEY")
    text, engine, note = asr.transcribe_ex(clip)
    assert engine == "whisper" and "WISPR_API_KEY" in note and wispr.seen == []


def test_server_error_retried_once_then_succeeds(wispr, clip):
    wispr.script = [(500, {"detail": "Error running inference"})]
    text, engine, _ = asr.transcribe_ex(clip)
    assert engine == "wispr" and len(wispr.seen) == 2


def test_server_error_twice_falls_back(wispr, clip):
    wispr.script = [(500, {"detail": "Error running inference"})] * 2
    text, engine, note = asr.transcribe_ex(clip)
    assert engine == "whisper" and "500" in note and len(wispr.seen) == 2


def test_daily_cap_stops_calls(wispr, clip, monkeypatch):
    monkeypatch.setattr(config, "WISPR_DAILY_MINUTES", 0.06)  # 3.6 s/day
    assert asr.transcribe_ex(clip)[1] == "wispr"          # 3 s used
    text, engine, note = asr.transcribe_ex(clip)          # would exceed the cap
    assert engine == "whisper" and "limit" in note and len(wispr.seen) == 1
    assert 0.049 < asr_wispr.minutes_used_today() < 0.051


def test_whisper_engine_never_calls_wispr(wispr, clip, monkeypatch):
    monkeypatch.setattr(config, "ASR_ENGINE", "whisper")
    assert asr.transcribe_ex(clip)[1] == "whisper" and wispr.seen == []


def test_forced_local_engine_for_internal_checks(wispr, clip):
    assert asr.transcribe(clip, engine="whisper") == "LOCAL WHISPER TEXT" and wispr.seen == []


def test_warm_up(wispr):
    assert asr_wispr.warm_up() is True


def test_too_long_rejected_before_upload(wispr, tmp_path):
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(16000 * 361, dtype=np.float32), 16000)  # 6 min 1 s
    text, engine, note = asr.transcribe_ex(str(path))
    assert engine == "whisper" and "6 min" in note and wispr.seen == []
