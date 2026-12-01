"""The web server: Gradio, the installable-app (PWA) files, and the protections in security.py."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from spasht import config
from spasht.security import (ConfigError, Policy, SecurityMiddleware, check_exposure, is_loopback, normalize_origin,
                             password_checker)

__all__ = ["ConfigError", "Settings", "build", "run"]

PWA_DIR = Path(__file__).resolve().parent.parent / "ui" / "pwa"
LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}

MANIFEST = {
    "id": "/",
    "name": "Spasht",
    "short_name": "Spasht",
    "description": "Record your voice once. Hear yourself in any accent.",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "background_color": "#F6F8F7",
    "theme_color": "#0E7C86",
    "lang": "en",
    "categories": ["productivity", "utilities"],
    "icons": [
        {"src": "/icons/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": "/icons/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
        {"src": "/icons/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
    ],
}


def _flag(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 7860
    username: str = ""
    password: str = field(default="", repr=False)  # never printed
    cert: str = ""
    key: str = ""
    behind_proxy: bool = False
    extra_hosts: frozenset[str] = frozenset()
    cors_origins: frozenset[str] = frozenset()  # websites allowed to call /api/ (the Vercel front end)

    @classmethod
    def from_env(cls, env=os.environ) -> "Settings":
        def get(name: str, default: str = "") -> str:
            return env.get(f"SPASHT_{name}", default).strip()

        try:
            port = int(get("PORT", "7860"))
        except ValueError:
            raise ConfigError("SPASHT_PORT must be a number.") from None
        s = cls(host=get("HOST", "127.0.0.1"), port=port, username=get("USERNAME"),
                password=env.get("SPASHT_PASSWORD", ""), cert=get("SSL_CERT"), key=get("SSL_KEY"),
                behind_proxy=_flag(get("BEHIND_PROXY")),
                extra_hosts=frozenset(h.strip().lower() for h in get("ALLOWED_HOSTS").split(",") if h.strip()),
                cors_origins=frozenset(o.strip() for o in get("CORS_ORIGINS").split(",") if o.strip()))
        s.validate()
        return s

    def validate(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ConfigError("SPASHT_PORT must be between 1 and 65535.")
        if bool(self.cert) != bool(self.key):
            raise ConfigError("Set both SPASHT_SSL_CERT and SPASHT_SSL_KEY, or neither.")
        for path in filter(None, (self.cert, self.key)):
            if not Path(path).is_file():
                raise ConfigError(f"HTTPS file not found: {path}")
        check_exposure(self.host, self.username, self.password, bool(self.cert), self.behind_proxy)
        origins = set()
        for o in self.cors_origins:
            clean = normalize_origin(o)
            if not clean:
                raise ConfigError(f"SPASHT_CORS_ORIGINS: '{o}' is not a web address like https://spasht.vercel.app "
                                  "('*' is not allowed).")
            if clean.startswith("http://") and not is_loopback(urlsplit(clean).hostname or ""):
                raise ConfigError(f"SPASHT_CORS_ORIGINS: {o} must use https:// (http:// is only for localhost).")
            origins.add(clean)
        self.cors_origins = frozenset(origins)
        if "*" in self.extra_hosts:
            raise ConfigError("SPASHT_ALLOWED_HOSTS must list real host names; '*' would turn the check off.")
        if (self.host in {"0.0.0.0", "::"} or self.behind_proxy) and not self.extra_hosts:
            raise ConfigError("Set SPASHT_ALLOWED_HOSTS to the name or address people will open, "
                              "for example: spasht.example.com")

    @property
    def https(self) -> bool:
        return bool(self.cert) or self.behind_proxy

    @property
    def allowed_hosts(self) -> frozenset[str]:
        own = set() if self.host in {"0.0.0.0", "::"} else {self.host.strip("[]").lower()}
        return frozenset(LOCAL_NAMES | own | self.extra_hosts)

    @property
    def url(self) -> str:
        # "localhost" rather than 127.0.0.1: the same address every time, so the installed app keeps working
        name = "localhost" if is_loopback(self.host) or self.host in {"0.0.0.0", "::"} else self.host
        return f"{'https' if self.cert else 'http'}://{name}:{self.port}"


def build(demo, settings: Settings, api=None, **look):
    """Put Gradio behind our own routes and protections. `look` is passed on: theme, css_paths, head."""
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    # These come before Gradio is mounted, so /manifest.json replaces Gradio's own.
    @app.get("/manifest.json")
    def manifest():
        return JSONResponse(MANIFEST, media_type="application/manifest+json")

    @app.get("/sw.js")
    def service_worker():  # no-cache: browsers must notice new versions
        return FileResponse(PWA_DIR / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})

    @app.get("/pwa.js")
    def pwa_script():
        return FileResponse(PWA_DIR / "pwa.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})

    @app.get("/offline.html")
    def offline():
        return FileResponse(PWA_DIR / "offline.html", media_type="text/html")

    icons = {p.name: p for p in (PWA_DIR / "icons").glob("*.png")}  # fixed list, so no path tricks are possible

    @app.get("/icons/{name}")
    def icon(name: str):
        if name not in icons:
            return JSONResponse({"detail": "Not found"}, status_code=404)
        return FileResponse(icons[name], media_type="image/png")

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    if api is not None:  # e.g. api.add_routes: the JSON API for the Vercel front end
        api(app)

    auth = password_checker(settings.username, settings.password) if settings.password else None
    app = gr.mount_gradio_app(
        app, demo, path="/", server_name=settings.host, server_port=settings.port, footer_links=[],
        auth=auth, max_file_size=f"{config.MAX_UPLOAD_MB}mb", show_error=False, ssr_mode=False, mcp_server=False,
        enable_monitoring=False, pwa=True, favicon_path=str(PWA_DIR.parent / "favicon.svg"),
        app_kwargs={"docs_url": None, "redoc_url": None, "openapi_url": None}, **look)

    policy = Policy(allowed_hosts=settings.allowed_hosts, https=settings.https, behind_proxy=settings.behind_proxy,
                    max_body=(config.MAX_UPLOAD_MB + 1) * 1024 * 1024,  # +1 MB for the form around the file
                    cors_origins=settings.cors_origins)
    return SecurityMiddleware(app, policy)


def run(app, settings: Settings) -> None:
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning", server_header=False,
                ssl_certfile=settings.cert or None, ssl_keyfile=settings.key or None,
                proxy_headers=False, timeout_keep_alive=30, lifespan="on")
