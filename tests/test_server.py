"""The web server: installable-app (PWA) files and request protections. No models are loaded."""
import io

import gradio as gr
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from spasht import server
from spasht.security import RateLimiter

GOOD_PASSWORD = "correct-horse-battery"


@pytest.fixture(scope="module")
def client():
    with gr.Blocks() as demo:
        gr.Markdown("test")
    with TestClient(server.build(demo, server.Settings()), base_url="http://localhost:7860") as c:
        yield c


# ---- PWA ----
def test_manifest_is_ours_and_installable(client):
    r = client.get("/manifest.json")
    m = r.json()
    assert r.headers["content-type"].startswith("application/manifest+json")
    assert (m["name"], m["display"], m["start_url"], m["scope"]) == ("Spasht", "standalone", "/", "/")
    assert {"any", "maskable"} <= {i["purpose"] for i in m["icons"]}
    for icon in m["icons"]:
        size = Image.open(io.BytesIO(client.get(icon["src"]).content)).size
        assert "x".join(map(str, size)) == icon["sizes"]


def test_service_worker_controls_the_whole_app(client):
    r = client.get("/sw.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-cache"
    for path in ("/offline.html", "/pwa.js", "/"):
        assert client.get(path).status_code == 200


def test_service_worker_never_saves_voice_data():
    sw = (server.PWA_DIR / "sw.js").read_text(encoding="utf-8")
    allowed = sw.split("const STATIC = [", 1)[1].split("]", 1)[0]
    assert allowed == '"/assets/", "/static/", "/icons/"'
    assert "gradio_api" not in sw


def test_unknown_icon_is_not_found(client):
    assert client.get("/icons/..%2Fsw.js").status_code == 404


# ---- protections ----
def test_security_headers(client):
    h = client.get("/").headers
    csp = h["content-security-policy"]
    assert "frame-ancestors 'none'" in csp and "http" not in csp  # no other site is allowed
    assert "'unsafe-eval'" in csp  # gr.HTML can't draw the page without it
    assert h["x-content-type-options"] == "nosniff" and "microphone=(self)" in h["permissions-policy"]


def test_unknown_host_is_refused(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("headers", [
    {"origin": "https://evil.example"}, {"origin": "null"}, {"origin": "http://localhost:9999"},
    {"sec-fetch-site": "cross-site"},
])
def test_other_websites_cannot_send_requests(client, headers):
    assert client.post("/gradio_api/queue/join", headers=headers, json={}).status_code == 403


def test_same_site_requests_are_allowed(client):
    r = client.post("/gradio_api/queue/join", headers={"origin": "http://localhost:7860"}, json={})
    assert r.status_code not in (400, 403)


def test_oversized_requests_are_refused(client):
    big = (server.config.MAX_UPLOAD_MB + 2) * 1024 * 1024
    r = client.post("/gradio_api/queue/join", headers={"content-length": str(big)}, content=b"x")
    assert r.status_code == 413


def test_rate_limit_and_recovery():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    assert [limiter.retry_after(("ip", "x"), 2, 60) for _ in range(3)][:2] == [0, 0]
    assert limiter.retry_after(("ip", "x"), 2, 60) > 0
    now[0] = 61
    assert limiter.retry_after(("ip", "x"), 2, 60) == 0


@pytest.mark.parametrize("env", [
    {"SPASHT_HOST": "0.0.0.0"},                                                                     # no password
    {"SPASHT_HOST": "0.0.0.0", "SPASHT_USERNAME": "me", "SPASHT_PASSWORD": GOOD_PASSWORD},          # no HTTPS
    {"SPASHT_USERNAME": "me", "SPASHT_PASSWORD": "short"},
    {"SPASHT_BEHIND_PROXY": "1", "SPASHT_USERNAME": "me", "SPASHT_PASSWORD": GOOD_PASSWORD},        # no host name
    {"SPASHT_PORT": "abc"},
])
def test_unsafe_settings_stop_the_app(env):
    with pytest.raises(server.ConfigError):
        server.Settings.from_env(env)


def test_safe_settings_start():
    assert server.Settings.from_env({}).url == "http://localhost:7860"
    s = server.Settings.from_env({"SPASHT_BEHIND_PROXY": "1", "SPASHT_ALLOWED_HOSTS": "spasht.example.com",
                                  "SPASHT_USERNAME": "me", "SPASHT_PASSWORD": GOOD_PASSWORD})
    assert "spasht.example.com" in s.allowed_hosts and GOOD_PASSWORD not in repr(s)
