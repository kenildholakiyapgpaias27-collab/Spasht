"""The JSON API used by the Vercel front end, and who may call it. No models are loaded."""
import json

import gradio as gr
import numpy as np
import pytest
from fastapi.testclient import TestClient

from spasht import api, server, workspace
from spasht.pipeline import PipelineError

SITE = "https://spasht.vercel.app"


def fake_convert(path, picked):
    assert open(path, "rb").read() == b"RIFF-fake"
    yield None, "whisper", None, None
    for aid in picked:
        if aid == "au":
            yield aid, "Australian", None, "voice missing"
        else:
            yield aid, aid.upper(), workspace.write_wav(np.zeros(160, dtype=np.float32), 16000), "text"


@pytest.fixture()
def client():
    with gr.Blocks() as demo:
        gr.Markdown("test")
    settings = server.Settings(cors_origins=frozenset({SITE + "/"}))
    settings.validate()
    app = server.build(demo, settings, api=lambda a: api.add_routes(a, convert_many=fake_convert))
    with TestClient(app, base_url="http://localhost:7860") as c:
        yield c


def post(client, accents="uk,au", origin=SITE, **headers):
    if origin:
        headers["origin"] = origin
    return client.post("/api/convert", files={"audio": ("rec.wav", b"RIFF-fake", "audio/wav")},
                       data={"accents": accents}, headers=headers)


def events(r):
    return [json.loads(line) for line in r.text.splitlines()]


def test_convert_streams_each_accent(client):
    r = post(client)
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == SITE
    ev = events(r)
    assert [e["type"] for e in ev] == ["heard", "result", "failed", "done"]
    assert ev[1]["audio"].startswith("data:audio/wav;base64,UklGR")  # a real WAV file
    assert ev[2]["reason"] == "voice missing" and ev[3] == {"type": "done", "ready": 1, "total": 2}


def test_preflight_is_answered_for_the_site(client):
    r = client.options("/api/convert", headers={"origin": SITE, "access-control-request-method": "POST"})
    assert r.status_code == 204 and r.headers["access-control-allow-origin"] == SITE


@pytest.mark.parametrize("origin", ["https://evil.example", "https://spasht.vercel.app.evil.example", "null"])
def test_other_websites_are_refused(client, origin):
    r = post(client, origin=origin, **{"sec-fetch-site": "cross-site"})
    assert r.status_code == 403 and "access-control-allow-origin" not in r.headers


def test_the_site_cannot_reach_the_gradio_page(client):
    r = client.post("/gradio_api/queue/join", json={}, headers={"origin": SITE})
    assert r.status_code == 403


def test_bad_requests(client):
    assert post(client, accents="").status_code == 400
    assert "klingon" in post(client, accents="uk,klingon").json()["detail"]


def test_accent_list(client):
    r = client.get("/api/accents", headers={"origin": SITE})
    body = r.json()
    assert {"uk", "us"} <= {a["id"] for a in body["quick"]} and body["default"][0] == "uk"
    assert r.headers["access-control-allow-origin"] == SITE


def test_pipeline_error_is_reported():
    def broken(path, picked):
        raise PipelineError("No speech detected.")
        yield
    lines = list(api.stream(workspace.new_path(), ["uk"], broken))
    assert json.loads(lines[0]) == {"type": "error", "message": "No speech detected."}


def test_busy_server_says_so(monkeypatch):
    monkeypatch.setattr(api, "_slots", __import__("threading").BoundedSemaphore(1))
    api._slots.acquire()
    lines = list(api.stream(workspace.new_path(), ["uk"], fake_convert))
    assert "busy" in json.loads(lines[0])["message"]


@pytest.mark.parametrize("origins", ["*", "http://spasht.vercel.app", "https://a.com/path", "spasht.vercel.app"])
def test_unsafe_origins_stop_the_app(origins):
    with pytest.raises(server.ConfigError):
        server.Settings.from_env({"SPASHT_CORS_ORIGINS": origins})


def test_localhost_origin_allowed_for_development():
    s = server.Settings.from_env({"SPASHT_CORS_ORIGINS": "http://localhost:5173, https://Spasht.vercel.app/"})
    assert s.cors_origins == {"http://localhost:5173", "https://spasht.vercel.app"}


def test_page_has_the_current_accent_list(tmp_path):
    """web/accents.js must match the catalog; if this fails run: python -m spasht.api --write-accents web/accents.js"""
    from pathlib import Path
    fresh = tmp_path / "accents.js"
    api.write_accents_js(str(fresh))
    assert (Path(__file__).parent.parent / "web" / "accents.js").read_text(encoding="utf-8") == fresh.read_text(encoding="utf-8")
