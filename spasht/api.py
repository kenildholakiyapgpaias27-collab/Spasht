"""A small JSON API for web pages hosted elsewhere (the Vercel front end in web/).

    GET  /api/health    -> {"status": "ok", "ready": bool}
    GET  /api/accents   -> {"quick": [...], "more": [...], "default": [...]}
    POST /api/convert   multipart form: audio=<file>, accents=uk,us  ->  NDJSON stream, one event per line:
        {"type": "heard", "engine": "whisper", "note": null}
        {"type": "result", "id": "uk", "name": "British", "audio": "data:audio/wav;base64,..."}
        {"type": "failed", "id": "au", "name": "Australian", "reason": "..."}
        {"type": "done", "ready": 1, "total": 2}
        {"type": "error", "message": "..."}      (instead of the above, if nothing could be made)
    POST /api/live      multipart form: audio=<one phrase>, accent=uk, session=<random id>, own_voice=1, mode=speak
        -> {"text": "...", "audio": "data:audio/wav;base64,..." | null, "voice": "Your voice", "seconds": 1.4}
        Live mode for Google Meet. mode=speak: the page cuts your microphone into phrases and plays each answer
        into a virtual microphone; the server remembers the session's voice for a few minutes, like live.py.
        mode=listen: the phrases come from the Meet tab (other people), so the stock voice is picked per phrase
        and nobody's voice is copied.

Only the origins in SPASHT_CORS_ORIGINS may call it from a browser (see security.py). The conversion is the
same one the Gradio page runs, so results match.
"""
import base64
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict

from spasht import accents, workspace

log = logging.getLogger("spasht.api")

MAX_WAITING = 4                       # one converts, a few wait; more are told to try again shortly
_slots = threading.BoundedSemaphore(MAX_WAITING)
_one_at_a_time = threading.Lock()     # the models share one GPU

# Live sessions: the stock voice picked from the first phrase, and (own-voice mode) the speaker's prepared voice.
SESSION_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
SESSION_MINUTES = 15
MAX_SESSIONS = 16
VOICE_SECONDS = 2.5                   # speech needed before copying someone's voice (same as live.py)
_sessions: "OrderedDict[str, dict]" = OrderedDict()
_sessions_lock = threading.Lock()


def _accent_lists() -> dict:
    items = [a for a in accents.all_accents() if a.id != accents.CUSTOM]
    quick = [{"id": a.id, "name": a.name, "region": a.region} for a in items if a.engine == "system"]
    more = [{"id": a.id, "name": a.name, "region": a.region, "about": a.about}
            for a in items if a.engine == "reference"]
    return {"quick": quick, "more": more, "default": [a for a in ("uk", "us", "au") if any(q["id"] == a for q in quick)]}


def _data_url(path: str) -> str:
    with open(path, "rb") as f:
        return "data:audio/wav;base64," + base64.b64encode(f.read()).decode("ascii")


def _line(event: dict) -> bytes:
    return (json.dumps(event, ensure_ascii=False) + "\n").encode()


def stream(audio_path: str, picked: list[str], convert_many):
    """Yield NDJSON lines for one conversion. A place in the queue is taken only once the stream starts, so a
    caller who leaves before that never holds one."""
    from spasht.pipeline import PipelineError
    if not _slots.acquire(blocking=False):
        _remove(audio_path)
        yield _line({"type": "error", "message": "Spasht is busy with other recordings. Try again in a minute."})
        return
    try:
        with _one_at_a_time:
            ready = total = 0
            for aid, name, out, extra in convert_many(audio_path, picked):
                if aid is None:
                    yield _line({"type": "heard", "engine": name, "note": extra})
                    continue
                total += 1
                if out is None:
                    yield _line({"type": "failed", "id": aid, "name": name, "reason": extra})
                else:
                    ready += 1
                    yield _line({"type": "result", "id": aid, "name": name, "audio": _data_url(out)})
            yield _line({"type": "done", "ready": ready, "total": total})
    except PipelineError as e:
        yield _line({"type": "error", "message": str(e)})
    except Exception:
        log.exception("Conversion failed")
        yield _line({"type": "error", "message": "Something went wrong on the server. Please try again."})
    finally:
        _remove(audio_path)
        _slots.release()


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass  # the workspace sweep deletes it later


def add_routes(app, is_ready=lambda: True, convert_many=None, live_phrase_fn=None) -> None:
    """Add the /api routes to a FastAPI app. `convert_many` and `live_phrase_fn` default to the real pipeline
    (tests pass fakes)."""
    from fastapi import File, Form, UploadFile
    from fastapi.responses import JSONResponse, StreamingResponse

    @app.get("/api/health")
    def health():
        return {"status": "ok", "ready": bool(is_ready())}

    @app.get("/api/accents")
    def accent_list():
        return _accent_lists()

    @app.post("/api/live")
    def live(audio: UploadFile = File(...), accent: str = Form(...), session: str = Form(...),
             own_voice: str = Form("0"), mode: str = Form("speak")):
        quick = {a.id for a in accents.all_accents() if a.engine == "system"}
        if accent not in quick:
            return JSONResponse({"detail": "Live mode works with the quick accents only."}, status_code=400)
        if mode not in ("speak", "listen"):
            return JSONResponse({"detail": "mode must be speak or listen."}, status_code=400)
        if not SESSION_ID.match(session):
            return JSONResponse({"detail": "Bad session id."}, status_code=400)
        path = workspace.new_path(".upload")
        with open(path, "wb") as f:
            while chunk := audio.file.read(1 << 20):
                f.write(chunk)
        try:
            return (live_phrase_fn or live_phrase)(path, accent, session, own_voice in ("1", "true", "on"),
                                                   listen=mode == "listen")
        except Exception:
            log.exception("Live phrase failed")
            return JSONResponse({"detail": "That phrase could not be converted."}, status_code=500)

    @app.post("/api/convert")
    def convert(audio: UploadFile = File(...), accents_: str = Form("", alias="accents")):
        picked = [a.strip() for a in accents_.split(",") if a.strip()]
        known = {a.id for a in accents.all_accents()}
        if not picked:
            return JSONResponse({"detail": "Tick at least one accent."}, status_code=400)
        unknown = [a for a in picked if a not in known]
        if unknown:
            return JSONResponse({"detail": f"Unknown accent: {', '.join(unknown)}"}, status_code=400)
        path = workspace.new_path(".upload")
        with open(path, "wb") as f:
            while chunk := audio.file.read(1 << 20):
                f.write(chunk)
        run = convert_many
        if run is None:
            from spasht.pipeline import convert_many as run
        return StreamingResponse(stream(path, picked, run), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _session(sid: str) -> dict:
    """This live session's memory. Old and surplus sessions are forgotten, voices included."""
    now = time.monotonic()
    with _sessions_lock:
        for key in [k for k, v in _sessions.items() if now - v["seen"] > SESSION_MINUTES * 60]:
            del _sessions[key]
        s = _sessions.setdefault(sid, {"gender": None, "voice": None, "heard": 0.0, "seen": now})
        s["seen"] = now
        _sessions.move_to_end(sid)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return s


def live_phrase(path: str, accent_id: str, sid: str, own_voice: bool, listen: bool = False) -> dict:
    """Convert one phrase for live mode: voice to text, accent voice, and (own-voice mode) the speaker's voice.
    `listen`: the phrase is someone else in the meeting, so pick the stock voice for each phrase, never clone."""
    from spasht import asr, audio, config, tts, voice_clone
    started = time.monotonic()
    s = {"gender": None, "voice": None, "heard": 0.0} if listen else _session(sid)
    own_voice = own_voice and not listen
    stock = out = clean = None
    try:
        with _one_at_a_time:
            if s["gender"] is None or (own_voice and s["voice"] is None):
                try:
                    clean = audio.prepare(path)
                except audio.AudioError:
                    clean = None
                if clean:
                    s["gender"] = s["gender"] or clean.stock_voice
                    s["heard"] += clean.seconds
                    if own_voice and s["voice"] is None and s["heard"] >= VOICE_SECONDS:
                        s["voice"] = voice_clone.prepare_voice(clean.voice_path)
            text = asr.transcribe(path, live=True).strip()
            if not text:
                return {"text": "", "audio": None, "voice": None, "seconds": round(time.monotonic() - started, 2)}
            gender = s["gender"] or "Male"
            stock = tts.synthesize(text, accent=accent_id, gender=gender)
            mine = own_voice and s["voice"] is not None
            out = voice_clone.clone(stock, s["voice"], steps=config.LIVE_VC_STEPS) if mine else stock
            voice = ("Your voice" if mine else "Learning your voice… (stock voice for now)" if own_voice
                     else f"Stock {gender.lower()} voice")
            return {"text": text, "audio": _data_url(out), "voice": voice,
                    "seconds": round(time.monotonic() - started, 2)}
    finally:
        workspace.remove(path, stock, out if out != stock else None,
                         *((clean.path, clean.voice_path) if clean else ()))


def write_accents_js(path: str) -> None:
    """Write the accent list the Vercel page shows before (or without) reaching the server."""
    body = json.dumps(_accent_lists(), ensure_ascii=False, indent=1)
    with open(path, "w", encoding="utf-8") as f:
        f.write("// Accent list built into the page, so it shows even while the server is asleep or unreachable.\n"
                "// The live list from the server (/api/accents) replaces it when the server answers.\n"
                "// Regenerate after changing spasht/accents.py:  python -m spasht.api --write-accents web/accents.js\n"
                f"window.SPASHT_ACCENTS = {body};\n")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Spasht API helpers")
    p.add_argument("--write-accents", metavar="PATH", required=True, help="write the page's built-in accent list")
    write_accents_js(p.parse_args().write_accents)
