"""Wispr Flow speech-to-text (cloud), per https://api-docs.wisprflow.ai.

    POST {base}/api   Authorization: Bearer <WISPR_API_KEY>
    body {"audio": <base64 16 kHz mono 16-bit WAV>, "language": ["en"], "context": {...}}
    -> {"id", "text", "detected_language", "total_time" (ms), "generated_tokens"}

Limits from the docs: 25 MB or 6 minutes of audio per request. Access needs an approved org
(enterprise@wisprflow.ai); the key comes from platform.wisprflow.ai > API Keys.
The key is read from the environment on this machine and never sent to the browser.
"""
import base64
import io
import json
import os
import time
from datetime import date
from pathlib import Path

import requests

from spasht import config

MAX_SECONDS = 6 * 60
MAX_BYTES = 25 * 1024 * 1024
SR = 16000


class WisprError(RuntimeError):
    """Any failure talking to Wispr Flow. `retryable` says whether trying again might help."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status, self.retryable = status, retryable


def api_key() -> str | None:
    key = os.getenv("WISPR_API_KEY", "").strip()
    return key or None


def configured() -> bool:
    return api_key() is not None


def _headers() -> dict:
    key = api_key()
    if not key:
        raise WisprError("WISPR_API_KEY is not set.", retryable=False)
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


# ---------- audio ----------

def encode_audio(audio_path: str) -> tuple[str, float]:
    """Any audio file -> (base64 of 16 kHz mono 16-bit PCM WAV, duration in seconds)."""
    import librosa
    import soundfile as sf
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    secs = len(y) / SR
    if secs > MAX_SECONDS:
        raise WisprError(f"Recording is {secs / 60:.1f} min; Wispr Flow accepts up to 6 min per request.", 413)
    buf = io.BytesIO()
    sf.write(buf, y, SR, subtype="PCM_16", format="WAV")
    raw = buf.getvalue()
    if len(raw) > MAX_BYTES:
        raise WisprError("Recording is over Wispr Flow's 25 MB limit.", 413)
    return base64.b64encode(raw).decode("ascii"), secs


# ---------- daily usage cap (the Wispr dashboard has no spending limit) ----------

def _usage_file() -> Path:
    return config.WISPR_USAGE_FILE


def minutes_used_today() -> float:
    try:
        d = json.loads(_usage_file().read_text(encoding="utf-8"))
        return float(d.get(date.today().isoformat(), 0.0))
    except (OSError, ValueError):
        return 0.0


def _record_usage(seconds: float) -> None:
    path = _usage_file()
    try:
        d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        d = {}
    today = date.today().isoformat()
    d = {today: round(float(d.get(today, 0.0)) + seconds / 60, 3)}  # keep only today
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d), encoding="utf-8")


# ---------- API calls ----------

def transcribe(audio_path: str, glossary: str = "", language: str = "en") -> str:
    """Audio file -> text via Wispr Flow. Raises WisprError on any failure (caller decides on fallback)."""
    b64, secs = encode_audio(audio_path)
    cap = config.WISPR_DAILY_MINUTES
    if cap and minutes_used_today() + secs / 60 > cap:
        raise WisprError(f"Daily Wispr Flow limit of {cap:g} minutes reached.", retryable=False)

    names = [t.strip() for t in glossary.split(",") if t.strip()]
    body = {"audio": b64, "language": [language], "properties": {}}  # docs disagree on whether properties is required
    if names:
        body["context"] = {"dictionary_context": names}

    last: WisprError | None = None
    for attempt in range(2):  # one retry, for server-side errors and network blips only
        try:
            r = requests.post(f"{config.WISPR_BASE_URL}/api", json=body, headers=_headers(), timeout=config.WISPR_TIMEOUT)
        except requests.RequestException as e:
            last = WisprError(f"Could not reach Wispr Flow ({type(e).__name__}).", retryable=True)
        else:
            if r.status_code == 200:
                text = (r.json().get("text") or "").strip()
                _record_usage(secs)
                return text
            detail = _detail(r)
            if r.status_code == 401:
                raise WisprError("Wispr Flow rejected the API key (401). Check WISPR_API_KEY.", 401)
            if r.status_code == 400:
                raise WisprError(f"Wispr Flow says the audio is invalid: {detail}", 400)
            if r.status_code == 413:
                raise WisprError("Recording is over Wispr Flow's 25 MB limit.", 413)
            last = WisprError(f"Wispr Flow error {r.status_code}: {detail}", r.status_code, retryable=r.status_code >= 500)
        if not last.retryable:
            break
        time.sleep(1.0)
    raise last


def warm_up() -> bool:
    """Ask Wispr Flow to warm its model so the first real request is faster. Never raises."""
    if not configured():
        return False
    try:
        r = requests.get(f"{config.WISPR_BASE_URL}/warmup_dash", headers=_headers(), timeout=10)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _detail(r: "requests.Response") -> str:
    try:
        return str(r.json().get("detail", r.text))[:200]
    except ValueError:
        return r.text[:200]
