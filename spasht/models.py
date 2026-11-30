"""Model downloads. Every file comes from a fixed revision, so a later change to a model repository
can't alter what Spasht loads. Files are cached by Hugging Face and fetched once."""
import logging
import threading
from pathlib import Path

CHATTERBOX = "ResembleAI/chatterbox"
TURBO = "ResembleAI/chatterbox-turbo"
PIPER = "rhasspy/piper-voices"

REVISIONS = {
    CHATTERBOX: "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
    TURBO: "749d1c1a46eb10492095d68fbcf55691ccf137cd",
    PIPER: "03b8afc6a42ab34599a268d00c874e0024f4345c",
}
# Other Whisper models can be chosen by name; only the ones Spasht picks itself are pinned.
WHISPER_REVISIONS = {
    "small.en": "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
    "large-v3-turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
}

_lock = threading.Lock()  # two requests must not download the same file at once
log = logging.getLogger("spasht.models")


class ModelUnavailable(RuntimeError):
    """A model is not on this computer and could not be downloaded."""


def cached_dir(repo: str, files: tuple[str, ...]) -> "Path | None":
    """Folder holding all `files` if they are already on this computer, else None. Never uses the network."""
    from huggingface_hub import hf_hub_download
    try:
        paths = [hf_hub_download(repo, f, revision=REVISIONS[repo], local_files_only=True) for f in files]
    except Exception:
        return None
    return Path(paths[0]).parent


def fetch_dir(repo: str, files: tuple[str, ...]) -> Path:
    """Like `cached_dir`, but downloads whatever is missing."""
    found = cached_dir(repo, files)
    if found:
        return found
    from huggingface_hub import hf_hub_download
    with _lock:
        log.info("Downloading %s (first use only)…", repo)
        try:
            paths = [hf_hub_download(repo, f, revision=REVISIONS[repo]) for f in files]
        except Exception as e:
            log.exception("Download failed: %s", repo)
            raise ModelUnavailable("A speech model could not be downloaded. Check the internet connection and "
                                   "free disk space, then try again.") from e
    return Path(paths[0]).parent
