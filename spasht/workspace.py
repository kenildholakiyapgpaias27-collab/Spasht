"""Temporary audio files. They contain people's voices, so they live in one private folder and are deleted.

The folder is created fresh for each run (readable only by this user on macOS and Linux; on Windows the
per-user temp folder is already private), files are removed after `config.KEEP_MINUTES`, and the whole
folder is removed when Spasht stops.
"""
import atexit
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

from spasht import config

_lock = threading.Lock()
_root: Path | None = None


def root() -> Path:
    global _root
    with _lock:
        if _root is None or not _root.exists():
            _root = Path(tempfile.mkdtemp(prefix="spasht-"))
            atexit.register(shutil.rmtree, _root, ignore_errors=True)
        return _root


def new_path(suffix: str = ".wav") -> str:
    """A new empty file. It is closed before returning, because Windows can't reopen an open temp file."""
    fd, path = tempfile.mkstemp(suffix=suffix, dir=root())
    os.close(fd)
    return path


def write_wav(samples, sample_rate: int) -> str:
    """Save mono audio as 16-bit WAV, which every browser can play."""
    import numpy as np
    import soundfile as sf
    path = new_path()
    sf.write(path, np.clip(np.asarray(samples).squeeze(), -1.0, 1.0), sample_rate, subtype="PCM_16")
    return path


def remove(*paths: "str | None") -> None:
    """Delete files this module created. Anything outside the private folder is left alone."""
    base = root().resolve()
    for p in paths:
        if p and Path(p).resolve().parent == base:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:  # Windows: still being read; sweep() will get it later
                pass


def sweep(max_age: "float | None" = None) -> int:
    """Delete files older than `max_age` seconds. Returns how many were removed."""
    max_age = config.KEEP_MINUTES * 60 if max_age is None else max_age
    cutoff, removed = time.time() - max_age, 0
    for p in root().iterdir():
        try:
            if p.is_file() and p.stat().st_mtime <= cutoff:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed
