"""Set up Spasht (first time only) and start it. The same command works on Windows, macOS and Ubuntu:

    python run.py              set up if needed, then start
    python run.py --setup      set up only
    python run.py --reinstall  rebuild the environment from scratch

Uses only Python's standard library. Packages go in ~/.spasht/venv, outside the project, so synced
folders such as OneDrive or iCloud don't upload gigabytes of files. Set SPASHT_VENV to move them.
"""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIREMENTS = HERE / "requirements.txt"
MIN, MAX = (3, 10), (3, 12)
TORCH, TORCHAUDIO = "torch==2.6.0", "torchaudio==2.6.0"
TORCH_INDEX = "https://download.pytorch.org/whl/"

PYTHON_HELP = {
    "Windows": "Install Python 3.12 from https://www.python.org/downloads/, then run:  py -3.12 run.py",
    "Darwin": "Install Python 3.12 (for example: brew install python@3.12), then run:  python3.12 run.py",
    "Linux": "Install Python 3.10-3.12 (Ubuntu 22.04 and 24.04 include one: sudo apt install python3 python3-venv), "
             "then run:  python3 run.py",
}


def problem(system: str, machine: str, version: tuple) -> "str | None":
    """Why Spasht can't run on this computer, or None if it can."""
    if not MIN <= tuple(version[:2]) <= MAX:
        return (f"Spasht needs Python 3.10, 3.11 or 3.12, but this is {version[0]}.{version[1]}.\n"
                + PYTHON_HELP.get(system, PYTHON_HELP["Linux"]))
    machine = machine.lower()
    if system == "Darwin" and machine == "x86_64":
        return ("Intel Macs aren't supported: the speech models need PyTorch 2.6, which has no Intel Mac version. "
                "(On an Apple silicon Mac, this means Python is running under Rosetta; install the arm64 version.)")
    if system == "Windows" and machine not in {"amd64", "x86_64"}:
        return "Windows on ARM isn't supported: PyTorch 2.6 has no version for it."
    return None


def torch_args(system: str, machine: str, nvidia: bool) -> "list[str] | None":
    """pip arguments for the PyTorch build that suits this computer, or None if PyPI's default is right."""
    if system == "Windows" and nvidia:  # PyPI's Windows build can't use the GPU
        return [f"{TORCH}+cu124", f"{TORCHAUDIO}+cu124", "--index-url", TORCH_INDEX + "cu124"]
    if system == "Linux" and machine.lower() in {"x86_64", "amd64"} and not nvidia:  # saves several GB of GPU files
        return [f"{TORCH}+cpu", f"{TORCHAUDIO}+cpu", "--index-url", TORCH_INDEX + "cpu"]
    return None


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def venv_dir() -> Path:
    return Path(os.getenv("SPASHT_VENV") or Path.home() / ".spasht" / "venv").expanduser()


def venv_python(folder: Path, system: str) -> Path:
    return folder / ("Scripts/python.exe" if system == "Windows" else "bin/python")


def setup(folder: Path, reinstall: bool) -> Path:
    system, machine = platform.system(), platform.machine()
    python, stamp = venv_python(folder, system), folder / ".spasht-installed"
    extra = torch_args(system, machine, has_nvidia())
    want = hashlib.sha256(REQUIREMENTS.read_bytes() + repr(extra).encode()).hexdigest()
    if not reinstall and python.exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == want:
        return python

    if reinstall and folder.exists() and not (folder / "pyvenv.cfg").exists():
        sys.exit(f"{folder} isn't a Python environment, so it won't be erased. Check SPASHT_VENV.")
    print(f"Setting up Spasht in {folder}\nThis downloads a few GB and can take 10-30 minutes. It only happens once.\n")
    if reinstall or not python.exists():
        try:
            venv.EnvBuilder(with_pip=True, clear=reinstall).create(folder)
        except (subprocess.CalledProcessError, OSError) as e:
            hint = "\nOn Ubuntu, run: sudo apt install python3-venv" if system == "Linux" else ""
            sys.exit(f"Could not create the Python environment: {e}{hint}")
    stamp.unlink(missing_ok=True)  # an interrupted install must not look finished
    pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    # Python 3.10 comes with pip 23.0, which can't install from PyTorch's site: it treats
    # typing-extensions and typing_extensions as different packages.
    steps = [pip + ["--upgrade", "pip>=24.1"]]
    steps += ([pip + extra] if extra else []) + [pip + ["-r", str(REQUIREMENTS)]]
    for step in steps:
        if subprocess.run(step).returncode != 0:
            sys.exit("\nSetup did not finish. Check the message above, then run this command again.")
    stamp.write_text(want, encoding="utf-8")
    print("\nSetup is complete.")
    return python


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up and start Spasht.")
    parser.add_argument("--setup", action="store_true", help="set up only; don't start the app")
    parser.add_argument("--reinstall", action="store_true", help="rebuild the environment from scratch")
    args = parser.parse_args()

    reason = problem(platform.system(), platform.machine(), sys.version_info)
    if reason:
        sys.exit(reason)
    python = setup(venv_dir(), args.reinstall)
    if args.setup:
        return 0
    try:
        return subprocess.run([str(python), str(HERE / "app.py")], cwd=HERE).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
