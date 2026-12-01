"""A small JSON API for web pages hosted elsewhere (the Vercel front end in web/).

    GET  /api/health    -> {"status": "ok", "ready": bool}
    GET  /api/accents   -> {"quick": [...], "more": [...], "default": [...]}
    POST /api/convert   multipart form: audio=<file>, accents=uk,us  ->  NDJSON stream, one event per line:
        {"type": "heard", "engine": "whisper", "note": null}
        {"type": "result", "id": "uk", "name": "British", "audio": "data:audio/wav;base64,..."}
        {"type": "failed", "id": "au", "name": "Australian", "reason": "..."}
        {"type": "done", "ready": 1, "total": 2}
        {"type": "error", "message": "..."}      (instead of the above, if nothing could be made)

Only the origins in SPASHT_CORS_ORIGINS may call it from a browser (see security.py). The conversion is the
same one the Gradio page runs, so results match.
"""
import base64
import json
import logging
import os
import threading

from spasht import accents, workspace

log = logging.getLogger("spasht.api")

MAX_WAITING = 4                       # one converts, a few wait; more are told to try again shortly
_slots = threading.BoundedSemaphore(MAX_WAITING)
_one_at_a_time = threading.Lock()     # the models share one GPU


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


def add_routes(app, is_ready=lambda: True, convert_many=None) -> None:
    """Add the /api routes to a FastAPI app. `convert_many` defaults to the real pipeline (tests pass a fake)."""
    from fastapi import File, Form, UploadFile
    from fastapi.responses import JSONResponse, StreamingResponse

    @app.get("/api/health")
    def health():
        return {"status": "ok", "ready": bool(is_ready())}

    @app.get("/api/accents")
    def accent_list():
        return _accent_lists()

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
