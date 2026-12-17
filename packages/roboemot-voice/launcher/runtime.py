"""The .runtime folder: installing into it, starting the service from it, and removing it.

Python packages, models, caches and temporary files all go there, or to VOICE_HOME if that is set.
This keeps the computer tidy. It is not a security sandbox: the code still runs as you.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from sondalab_palette.term import TermError

PROJECT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("VOICE_HOME") or PROJECT / ".runtime").resolve()
MARKER = ROOT / ".voice-service-home"
INSTALLED = ROOT / "installed.txt"
LOGS = ROOT / "logs"
WINDOWS = os.name == "nt"
BIN = "Scripts" if WINDOWS else "bin"
EXE = ".exe" if WINDOWS else ""
PYTHON = ROOT / "venv" / BIN / f"python{EXE}"
PYTHON_VERSION = "3.13"
UV_VERSION = "0.13.5"  # fetched into ROOT when the computer has no recent uv
COMMAND = f"{'python' if WINDOWS else 'python3'} roboemot.py"


def environment(**extra: str) -> dict[str, str]:
    """This process's environment, with every folder that packages write to moved into ROOT."""
    home, cache = ROOT / "home", ROOT / "cache"
    env = {
        **os.environ,
        "HOME": home, "XDG_CACHE_HOME": cache, "XDG_CONFIG_HOME": home / ".config", "XDG_DATA_HOME": home / ".local/share",
        "TMPDIR": ROOT / "tmp", "TEMP": ROOT / "tmp", "TMP": ROOT / "tmp",
        "HF_HOME": cache / "huggingface", "TORCH_HOME": cache / "torch", "CUDA_CACHE_PATH": cache / "cuda",
        "NUMBA_CACHE_DIR": cache / "numba", "UV_CACHE_DIR": cache / "uv", "UV_PYTHON_INSTALL_DIR": ROOT / "python",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # never send a saved Hugging Face login
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
        **extra,
    }
    if WINDOWS:
        env.update({"USERPROFILE": home, "APPDATA": home / "AppData/Roaming", "LOCALAPPDATA": home / "AppData/Local"})
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(name, None)
    return {name: str(value) for name, value in env.items()}


def higgs() -> bool:
    """Whether Higgs does the speaking, which is the default."""
    return os.environ.get("TTS_ENGINE", "higgs") == "higgs"


def check_computer():
    """Stop early where something has no build, instead of failing half-way through the download."""
    if platform.system() != "Darwin":
        if higgs() and not (shutil.which("nvidia-smi") and platform.machine() in ("AMD64", "x86_64")):
            raise TermError("This computer cannot run the voice model", "Higgs needs an NVIDIA graphics card on Windows or "
                            "Linux, or a Mac with Apple Silicon", "set TTS_ENGINE=kitten, a plainer and slower voice")
        return
    if platform.machine() != "arm64":
        raise TermError("This Mac or this Python is not supported",
                        "PyTorch needs an Apple Silicon Mac and a Python built for it, but this one reports "
                        f"{platform.machine()}")
    version = platform.mac_ver()[0]
    if version and int(version.split(".")[0]) < 14:
        raise TermError("This macOS is too old", f"PyTorch needs macOS 14 or newer, and this is {version}")


def _fingerprint() -> str:
    return hashlib.sha256((PROJECT / "pyproject.toml").read_bytes()).hexdigest()


def installed() -> bool:
    """Whether the packages match pyproject.toml. False after an update, so start installs the difference."""
    return PYTHON.exists() and INSTALLED.exists() and INSTALLED.read_text().strip() == _fingerprint()


def models_downloaded(asr: str = "KittenML/kitten-asr-small-enhanced") -> bool:
    hub = ROOT / "cache" / "huggingface" / "hub"
    needed = [asr.replace("/", "--"), "audio-cpp--audio.cpp-gguf" if higgs() else "KittenML--kitten-tts-2"]
    return all(any(hub.glob(f"models--{name}/snapshots/*/*")) for name in needed)


def prepare_folder():
    if ROOT.exists() and not MARKER.exists() and any(ROOT.iterdir()):
        raise TermError(f"{ROOT} already exists", "this script did not make that folder, so nothing was changed",
                        "set VOICE_HOME to another folder")
    for folder in (ROOT, LOGS, ROOT / "tmp", ROOT / "cache", ROOT / "home" / "AppData" / "Roaming" if WINDOWS
                   else ROOT / "home", ROOT / "home" / "AppData" / "Local" if WINDOWS else ROOT / "home"):
        folder.mkdir(parents=True, exist_ok=True)
    MARKER.touch()


def tail(log: Path, lines: int = 3) -> str:
    """The end of a log, or the error in it when there is one."""
    try:
        text = [line.strip() for line in log.read_text("utf-8", "replace").splitlines() if line.strip()]
    except OSError:
        return ""
    errors = [line for line in text if re.match(r"(SystemExit|error|[\w.]+(Error|Exception)): ", line)]
    return (errors[-1] if errors else " ".join(text[-lines:]))[:600]


def run(command: list, log: Path, what: str, debug: bool):
    """Run an installer command. Its output goes to `log`, or straight to the terminal with --debug."""
    command = [str(part) for part in command]
    try:
        if debug:
            code = subprocess.run(command, env=environment(), cwd=ROOT).returncode
        else:
            with log.open("ab") as sink:
                code = subprocess.run(command, env=environment(), cwd=ROOT, stdin=subprocess.DEVNULL,
                                      stdout=sink, stderr=subprocess.STDOUT).returncode
    except OSError as exc:
        raise TermError(what, str(exc), f"{COMMAND} setup --debug") from None
    if code:
        why = f"exit {code}" if debug else f"{tail(log)} (exit {code}, log in {log})"
        raise TermError(what, why, f"{COMMAND} setup --debug")


def find_uv(log: Path, debug: bool) -> Path:
    """A uv that is recent enough: the computer's own, or a private copy in ROOT."""
    if own := shutil.which("uv"):
        try:
            found = re.search(r"(\d+)\.(\d+)", subprocess.run([own, "--version"], capture_output=True, text=True).stdout)
            if found and (int(found[1]), int(found[2])) >= (0, 8):
                return Path(own)
        except OSError:
            pass
    private = ROOT / "tools" / BIN / f"uv{EXE}"
    if not private.exists():
        failed = "Could not get the installer uv"
        try:
            run([sys.executable, "-m", "venv", ROOT / "tools"], log, failed, debug)
        except TermError as exc:
            # Debian and Ubuntu ship Python without this part.
            if platform.system() == "Linux":
                raise TermError(failed, exc.why, "sudo apt install python3-venv") from None
            raise
        run([ROOT / "tools" / BIN / f"python{EXE}", "-m", "pip", "install", "--only-binary", ":all:",
             f"uv=={UV_VERSION}"], log, failed, debug)
    return private


def install(ui):
    check_computer()
    prepare_folder()
    log = LOGS / "setup.log"
    log.write_bytes(b"")
    with ui.step("Preparing Python…") as step:
        uv = find_uv(log, ui.debug)
        # Uses a Python already on this computer if it fits. Otherwise uv puts one into ROOT.
        run([uv, "venv", ROOT / "venv", "--python", PYTHON_VERSION, "--python-preference", "system",
             "--no-config", "--allow-existing"], log, "Could not prepare Python", ui.debug)
        step.done("Prepared Python", PYTHON_VERSION)
    with ui.step("Installing PyTorch…") as step:
        # First and separately, so the build matches the graphics card.
        run([uv, "pip", "install", "--no-config", "--python", PYTHON, "torch", "torchaudio", "--torch-backend=auto"],
            log, "Could not install PyTorch", ui.debug)
        step.done("Installed PyTorch", step.seconds)
    with ui.step("Installing packages…") as step:
        run([uv, "pip", "install", "--no-config", "--python", PYTHON, "-r", PROJECT / "pyproject.toml"],
            log, "Could not install the packages", ui.debug)
        step.done("Installed packages", step.seconds)
    INSTALLED.write_text(_fingerprint() + "\n")


def check_ours():
    if not MARKER.exists():
        raise TermError(f"Could not remove {ROOT}", "this script did not make that folder, so it was left alone")


def remove():
    check_ours()
    if WINDOWS:
        # rd copes with very long paths and removes links without following them.
        subprocess.run(f'cmd /c rd /s /q "\\\\?\\{ROOT}"', capture_output=True)
    else:
        shutil.rmtree(ROOT, ignore_errors=True)  # does not follow links
    if ROOT.exists():
        MARKER.touch()  # so clean can be run again
        raise TermError(f"Could not remove all of {ROOT}", "some files are still in use",
                        f"stop the service, then run {COMMAND} clean")
