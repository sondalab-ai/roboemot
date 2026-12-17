#!/usr/bin/env python3
"""Installs, sets up and starts the voice service on Windows, macOS and Linux.

    python roboemot.py            (python3 on macOS and Linux)

It asks for everything it needs. README.md lists the commands, flags and environment variables.
Needs only Python 3.9 or newer: it installs the rest into the .runtime folder next to this file.
"""

from __future__ import annotations

import argparse
import difflib
import errno
import ipaddress
import json
import os
import secrets
import hashlib
import signal
import socket
import ssl
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "launcher"))

import llm  # noqa: E402
import runtime  # noqa: E402
from runtime import COMMAND, ROOT  # noqa: E402
from sondalab_palette import term  # noqa: E402
from ui import UI, TermError  # noqa: E402

VERSION = "1.16.0"
ABOUT = "Send speech, get a spoken reply with a fitting emotion."
COMMANDS = {
    "start": "ask what is needed, then start the service (the default)",
    "setup": "only install or update the packages",
    "check": "show what is ready and change nothing",
    "clean": "delete the installed packages and speech models",
}
LOOPBACK = ("127.0.0.1", "localhost", "::1")
WILDCARD = ("0.0.0.0", "::")
MIN_KEY = 16


# --- host and port ------------------------------------------------------------


def lan_address() -> str | None:
    """This computer's address on its network. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            address = s.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith("127.") or address == "0.0.0.0" else address


def try_bind(host: str, port: int) -> OSError | None:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        if os.name == "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as exc:
            return exc
    return None


def check_host(text: str) -> str:
    text = text.strip().strip("[]")
    if text != "localhost":
        try:
            ipaddress.ip_address(text)
        except ValueError:
            raise ValueError("Type an IP address, such as 192.168.1.20") from None
    if try_bind(text, 0):
        raise ValueError(f"{text} is not an address of this computer")
    return text


def port_checker(host: str):
    def check(text: str) -> int:
        if not (text.isascii() and text.isdigit() and 1 <= int(text) <= 65535):
            raise ValueError("Type a number from 1 to 65535")
        problem = try_bind(host, int(text))
        if problem and problem.errno in (errno.EADDRINUSE, errno.EACCES, 10048, 10013):
            raise ValueError(f"Port {text} is in use or not allowed")
        if problem:
            raise ValueError(f"Port {text} cannot be used: {problem.strerror}")
        return int(text)
    return check


def free_port(host: str) -> int:
    return next((p for p in range(8100, 8120) if not try_bind(host, p)), 8100)


def check_key(text: str) -> str:
    if len(text) < MIN_KEY:
        raise ValueError(f"Use at least {MIN_KEY} characters")
    if not text.isascii() or not text.isprintable() or " " in text:
        raise ValueError("Use letters, digits and symbols, without spaces")
    return text


def given(check, value: str, name: str):
    """Check a value that came from a flag or variable."""
    try:
        return check(value)
    except ValueError as exc:
        raise TermError(f"Could not use {name}", str(exc)) from None


def needs_answer(ui: UI, args, flag: str, what: str) -> bool:
    """Whether to ask. Without a terminal and without --yes this stops and names what is missing."""
    if args.yes:
        return False
    return term.needs_prompt(flag, given=False, what=what, command=COMMAND, isatty=ui.can_ask)


def ask_https(ui: UI, args, public: bool) -> bool:
    if os.environ.get("TLS_CERT", "").strip():
        return True
    if args.https is not None:
        return args.https
    if wanted := os.environ.get("HTTPS", "").strip().lower():
        return wanted in ("1", "true", "yes", "on")
    if not public or args.yes or not ui.can_ask:
        return False
    options = [("Encrypted, with HTTPS", "with a certificate made on this computer, browsers warn once"),
               ("Plain HTTP", "only on a network you trust")]
    return ui.choose("How does traffic travel?", options) == 0


def ask_access(ui: UI, args) -> tuple[str, int, str, bool, bool]:
    """Return (host, port, API key, whether the key was made here, HTTPS)."""
    env_host, env_port, key = (os.environ.get(n, "").strip() for n in ("HOST", "PORT", "VOICE_API_KEY"))
    made = False

    if wanted := args.host or env_host:
        host = given(check_host, wanted, "--host" if args.host else "HOST")
    elif not needs_answer(ui, args, "--host 127.0.0.1", "No host was given"):
        host = "127.0.0.1"
    else:
        lan = lan_address()
        options = [("This computer only", "127.0.0.1"),
                   ("Devices on my network", f"0.0.0.0, reached at {lan}" if lan else "0.0.0.0"),
                   ("Another address", "type one of this computer's addresses")]
        host = ("127.0.0.1", "0.0.0.0", None)[ui.choose("Who can use the service?", options)]
        host = host or ui.ask("Host:", check=check_host)

    if wanted := str(args.port or "") or env_port:
        port = given(port_checker(host), wanted, "--port" if args.port else "PORT")
    elif not needs_answer(ui, args, "--port 8100", "No port was given"):
        port = given(port_checker(host), "8100", "port 8100")
    else:
        port = ui.ask("Port:", str(free_port(host)), port_checker(host))

    public = host not in LOOPBACK
    https = ask_https(ui, args, public)
    if key:
        key = given(check_key, key, "VOICE_API_KEY") if public else key
    elif args.yes or not ui.can_ask:
        if public:
            raise TermError("An API key is needed", f"{host} can be reached by other devices, and VOICE_API_KEY is not set",
                            "set VOICE_API_KEY to a long random text")
    else:
        options = [("Make a key for me", "shown once the service runs"), ("Type my own key", f"{MIN_KEY} characters or more")]
        if not public:
            options.insert(0, ("No key", "other websites are refused anyway"))
        elif ui.menus:
            ui.note("Other devices can reach this address, so they need a key." + (
                "" if https else " Traffic is not encrypted: use it only on a network you trust."))
        picked = options[ui.choose("How is the service protected?", options)][0]
        if picked.startswith("Make"):
            key, made = secrets.token_urlsafe(24), True
        elif picked.startswith("Type"):
            key = ui.ask("API key for the voice service (hidden):", check=check_key, hidden=True)
    return host, port, key, made, https


# --- language model -----------------------------------------------------------


def typed_key(text: str) -> str:
    if not text:
        raise ValueError("Nothing was typed")
    return optional_key(text)


def optional_key(text: str) -> str:
    if not text.isascii() or not text.isprintable() or " " in text:
        raise ValueError("The key has characters that no key has. Copy it again")
    return text


def connect(ui: UI, args, running: str, url: str, key: str, attempt, url_question: str, key_question: str,
            key_check=typed_key):
    """Run attempt(url, key), and ask again for whatever was wrong, up to three times."""
    for left in (2, 1, 0):
        try:
            with ui.step(running) as step:
                result = attempt(url, key, step)
            return url, key, result
        except (llm.BadKey, llm.Unreachable) as exc:
            if not left or args.yes or not ui.can_ask:
                raise
            ui.problem(exc)
            if isinstance(exc, llm.BadKey):
                key = ui.ask(key_question, check=key_check, hidden=True)
            else:
                url = ui.ask(url_question, url, llm.clean_url)


def ask_hearing(ui: UI, args, studio: bool) -> llm.Setup:
    """Which speech recogniser, and with Studio where the language model runs: suggested from the GPU's memory."""
    total = llm.total_gpu_mb()
    layers = args.gpu_layers
    if wanted := args.hearing or os.environ.get("ASR_MODEL", "").strip() or os.environ.get("HEARING", "").strip().lower():
        asr = llm.HEARING.get(wanted, wanted)
        if not args.hearing and "/" not in asr:
            raise TermError("Could not use HEARING", f"{wanted} is not fast or accurate")
        setup = llm.setup_for(asr, total if studio else None)
    elif studio:
        options = llm.setups(total)
        if len(options) > 1 and layers is None and ui.can_ask and not args.yes:
            ui.note(f"This computer's GPU has {total / 1024:.0f} GB of memory. Both of these fit:")
            setup = options[ui.choose("How should speech and the language model share it?",
                                      [(s.name, s.about) for s in options])]
        else:
            setup = options[0]
    else:
        # Another server: where it keeps its model is up to it, so only what is free now counts.
        free = llm.free_gpu_mb()
        fits = free is not None and free >= llm.SPEECH_NEEDS_MB[llm.MEDIUM]
        setup = llm.setup_for(llm.MEDIUM if fits else llm.SMALL, None)
        if fits and ui.can_ask and not args.yes:
            options = [("Accurate hearing", "about four times fewer misheard words, 2.5 GB more GPU memory"),
                       ("Quick start", "small speech recogniser, 2.5 GB less GPU memory")]
            setup = llm.setup_for((llm.MEDIUM, llm.SMALL)[ui.choose("Which speech recogniser?", options)], None)
    if layers is not None:
        setup.gpu_layers = layers
    return setup


def use_studio(ui: UI, args, url: str, key: str) -> dict[str, str]:
    question = "Unsloth Studio API key (hidden):"
    if not key:
        if args.yes or not ui.can_ask:
            raise TermError("Unsloth Studio needs an API key", "LLM_API_KEY is not set", "set LLM_API_KEY to a key made in Studio")
        ui.note("Create a key in Unsloth Studio under its API settings. It is not saved and not shown.")
        key = ui.ask(question, check=typed_key, hidden=True)

    def attempt(url, key, step):
        studio = llm.Studio(url, key)
        studio.refresh()
        step.done("Connected to Studio", studio.loaded or "no model loaded")
        return studio

    url, key, studio = connect(ui, args, "Connecting to Studio…", url, key, attempt, "Unsloth Studio address:", question)
    setup = ask_hearing(ui, args, studio=True)
    studio.gpu_layers = setup.gpu_layers

    if not studio.ready():
        if not studio.downloaded():
            raise TermError("The language model is not downloaded", f"Studio has no complete copy of {llm.MODEL}",
                            f"download {llm.MODEL} ({llm.VARIANT}) in Studio")
        if busy := studio.status.get("loading"):
            raise TermError("Studio is busy", f"it is loading {busy}", f"{COMMAND}, once it is done")
        other = studio.loaded and studio.status.get("model_identifier") != llm.MODEL
        if other and not args.replace:
            if args.yes or not ui.can_ask:
                raise TermError("Studio is using another model", f"{studio.loaded} would be unloaded", f"{COMMAND} --replace")
            if not ui.confirm(f"Unload {studio.loaded} and load {llm.MODEL}?"):
                raise TermError("Studio kept its model", "the voice service needs a language model",
                                f"{COMMAND} --llm-url {url}/v1")
        reload = True
        if studio.loaded and not other and ui.can_ask and not args.yes:
            ui.note("Studio has the right model loaded, but with settings that can leave too little GPU memory for speech.")
            reload = ui.confirm("Load it again with the recommended settings?", default=True)
        if reload:
            with ui.step("Loading the model…") as step:
                step.hint = "can take a few minutes"
                if studio.loaded:
                    studio.unload()
                studio.load()
                step.done("Loaded the model", f"{llm.MODEL} in {step.seconds}")

    with ui.step("Asking for a reply…") as step:
        llm.try_reply(f"{url}/v1", key, "default", llm.EXTRA)
        step.done("Language model replied", step.seconds)
    return {"LLM_URL": f"{url}/v1", "LLM_API_KEY": key, "LLM_MODEL": "default",
            "LLM_EXTRA_JSON": json.dumps(llm.EXTRA), "LLM_TIMEOUT": os.environ.get("LLM_TIMEOUT", "120"),
            "ASR_MODEL": setup.asr, "name": llm.MODEL, "hearing": hearing(setup)}


def use_server(ui: UI, args, url: str, key: str) -> dict[str, str]:
    asking = ui.can_ask and not args.yes
    if not url:
        url = ui.ask("Server address, including /v1:", "http://127.0.0.1:11434/v1", llm.clean_url)
    question = "API key for that server (hidden, Enter for none):"
    if not key and asking:
        key = ui.ask(question, check=optional_key, hidden=True)

    def attempt(url, key, step):
        try:
            names = llm.models(url, key)
        except (llm.BadKey, llm.Unreachable):
            raise
        except TermError:
            names = []  # some servers have no list of models
        step.done("Connected to the server", f"{len(names)} models" if len(names) != 1 else names[0])
        return names

    url, key, names = connect(ui, args, "Connecting to the server…", url, key, attempt,
                              "Server address, including /v1:", question, optional_key)
    model = args.model or os.environ.get("LLM_MODEL") or (names[0] if len(names) == 1 else "")
    if not model:
        if not asking:
            raise TermError("No model was chosen", f"the server offers {', '.join(names[:5]) or 'no list of models'}",
                            f"{COMMAND} --model NAME")
        if 1 < len(names) <= 12:
            model = names[ui.choose("Which model?", [(name, "") for name in names])]
        else:
            model = ui.ask("Model name:", check=typed_key)
    extra = None
    if text := os.environ.get("LLM_EXTRA_JSON"):
        try:
            extra = json.loads(text)
        except ValueError:
            pass
        if not isinstance(extra, dict):
            raise TermError("Could not use LLM_EXTRA_JSON", "it is not a JSON object")
    with ui.step("Asking for a reply…") as step:
        if extra is None:
            extra = llm.settings_that_reply(url, key, model)
        else:
            llm.try_reply(url, key, model, extra)
        step.done("Language model replied", step.seconds + (", with thinking turned off" if extra in llm.NO_THINKING else ""))
    setup = ask_hearing(ui, args, studio=False)
    return {"LLM_URL": url, "LLM_API_KEY": key, "LLM_MODEL": model, "LLM_EXTRA_JSON": json.dumps(extra),
            "ASR_MODEL": setup.asr, "name": model, "hearing": hearing(setup, placed=False)}


def hearing(setup: llm.Setup, placed: bool = True) -> str:
    what = {llm.SMALL: "small speech recogniser", llm.MEDIUM: "medium speech recogniser"}.get(setup.asr, setup.asr)
    if not placed:
        return what
    return f"{what}, language model " + ("on the GPU" if setup.gpu_layers else "in RAM")


def ask_llm(ui: UI, args) -> dict[str, str]:
    key = os.environ.get("LLM_API_KEY", "").strip()
    server = args.llm_url or os.environ.get("LLM_URL", "")
    if args.studio_url:
        return use_studio(ui, args, given(llm.clean_url, args.studio_url, "--studio-url"), key)
    if server:
        return use_server(ui, args, given(llm.clean_url, server, "--llm-url" if args.llm_url else "LLM_URL"), key)
    if needs_answer(ui, args, f"--studio-url {llm.STUDIO_URL}", "No language model was given"):
        options = [("Unsloth Studio", "loads the recommended model with the right settings"),
                   ("Another server", "any with an OpenAI-compatible API")]
        if ui.choose("Which language model?", options):
            return use_server(ui, args, "", key)
    return use_studio(ui, args, llm.STUDIO_URL, key)


# --- the service --------------------------------------------------------------


def address(host: str, port: int, https: bool = False) -> str:
    """The URL to open on this computer."""
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    scheme = "https" if https else "http"
    return f"{scheme}://[{host}]:{port}" if ":" in host else f"{scheme}://{host}:{port}"


def fingerprint(cert: Path) -> str:
    """SHA-256 of a certificate, as browsers show it."""
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text("ascii"))).hexdigest().upper()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


def healthy(url: str) -> bool:
    # Only asks our own service whether it is up, on this computer, so its certificate needs no checking.
    unchecked = ssl.create_default_context()
    unchecked.check_hostname, unchecked.verify_mode = False, ssl.CERT_NONE
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=unchecked))
        with opener.open(f"{url}/health", timeout=2) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def stop(child: subprocess.Popen, wait: float):
    """Give the service time to finish its current reply, then insist."""
    for end in (lambda: None, child.terminate, child.kill):
        end()
        try:
            child.wait(wait)
            return
        except subprocess.TimeoutExpired:
            wait = 10


def serve(ui: UI, host: str, port: int, key: str, made: bool, https: bool, model: dict[str, str]):
    url, log = address(host, port, https), runtime.LOGS / "service.log"
    name, heard = model.pop("name"), model.pop("hearing")
    runtime.LOGS.mkdir(exist_ok=True)
    own = os.environ.get("TLS_CERT", "").strip()
    folder = Path(os.environ.get("TLS_FOLDER") or ROOT / "tls")
    secure = {"HTTPS": "1", "TLS_FOLDER": str(folder)} if https else {"HTTPS": "0"}
    env = runtime.environment(HOST=host, PORT=str(port), VOICE_API_KEY=key, **secure, **model)
    sink = None if ui.debug else log.open("wb")
    child, asked = None, False
    try:
        with ui.step("Starting the service…") as step:
            if not runtime.models_downloaded(model["ASR_MODEL"]):
                step.hint = "downloading the speech models, about 7 GB" if model["ASR_MODEL"] != llm.MEDIUM \
                    else "downloading the speech models, up to 11 GB"
            child = subprocess.Popen([str(runtime.PYTHON), "-m", "voice_service"], cwd=runtime.PROJECT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT if sink else None)
            while not healthy(url):
                if child.poll() is not None:
                    why = f"exit {child.returncode}" if ui.debug else f"{runtime.tail(log)} (exit {child.returncode}, log in {log})"
                    raise TermError("Could not start the service", why, f"{COMMAND} --debug")
                time.sleep(0.5)
            step.done("Started the service", step.seconds)

        ui.out()
        ui.heading("Service")
        ui.fact("Dashboard", url)
        if host in WILDCARD and (lan := lan_address()):
            ui.fact("From other devices", f"{'https' if https else 'http'}://{lan}:{port}")
        if https and own:
            ui.fact("Certificate", own)
        elif https:
            ui.fact("Certificate", f"made on this computer, {folder / 'cert.pem'}")
            ui.fact("SHA-256", fingerprint(folder / "cert.pem"))
            ui.note("Browsers warn about it once. Check that the fingerprint they show matches, then continue to the site "
                    "(Advanced, then Continue or Accept the risk).")
        ui.fact("API key", f"{key} (not saved, copy it now)" if made else "the one you gave" if key else "none")
        ui.fact("Language model", name)
        ui.fact("Setup", heard)
        ui.fact("Log", "this terminal" if ui.debug else str(log))
        ui.out()
        ui.err("    " + term.key_hints([("ctrl-c", "stop")], ascii=ui.ascii, mode=ui.mode))
        while child.poll() is None:
            time.sleep(0.5)
        raise TermError("The service stopped by itself", f"exit {child.returncode}" if ui.debug
                        else f"{runtime.tail(log)} (exit {child.returncode}, log in {log})", f"{COMMAND} --debug")
    except KeyboardInterrupt:
        asked = True
        # ctrl-c also reached the service, which first finishes what it is doing.
        with ui.step("Stopping the service…") as step:
            if child:
                stop(child, 20)
            step.done("Stopped the service")
    finally:
        if child and child.poll() is None and not asked:
            stop(child, 0)
        if sink:
            sink.close()


# --- commands -----------------------------------------------------------------


def setup(ui: UI, args, ask: bool):
    if ask and not runtime.PYTHON.exists() and needs_answer(ui, args, "--yes", "The service is not installed"):
        if not ui.confirm(f"Install into {ROOT}? Needs about 14 GB with the speech models.", default=True):
            raise TermError("Nothing was installed", "the service needs its packages", f"{COMMAND} setup")
    runtime.install(ui)


def start(ui: UI, args):
    if not runtime.installed():
        setup(ui, args, ask=True)
    host, port, key, made, https = ask_access(ui, args)
    model = ask_llm(ui, args)
    free, needs = llm.free_gpu_mb(), llm.SPEECH_NEEDS_MB.get(model["ASR_MODEL"], llm.SPEECH_NEEDS_MB[llm.MEDIUM])
    if free is not None and free < needs:
        ui.line("warn", "Little free GPU memory", f"{free} MB, and speech needs about {needs} MB")
        ui.note("If replies get slow or it does not start, close other GPU apps, or use --hearing fast "
                "or --gpu-layers 0 to keep the language model in RAM.")
    serve(ui, host, port, key, made, https, model)


def check(ui: UI, args) -> int:
    counts = {"done": 0, "warn": 0, "failed": 0}

    def report(glyph, label, detail):
        counts[glyph] = counts.get(glyph, 0) + 1
        ui.result(glyph, label, detail)

    ui.heading("Checks")
    if runtime.installed():
        report("done", "Packages", f"installed in {ROOT}")
    elif runtime.PYTHON.exists():
        report("warn", "Packages", "need an update, which start does by itself")
    else:
        report("failed", "Packages", f"not installed, run {COMMAND}")
    asr = llm.HEARING.get(os.environ.get("HEARING", "").strip().lower()) or os.environ.get("ASR_MODEL", "").strip() or llm.SMALL
    downloaded = runtime.models_downloaded(asr)
    report("done" if downloaded else "warn", "Speech models",
           "downloaded" if downloaded else "downloaded at the first start, about 7 GB")
    free = llm.free_gpu_mb()
    if free is not None:
        needs = llm.SPEECH_NEEDS_MB.get(asr, llm.SPEECH_NEEDS_MB[llm.MEDIUM])
        report("done" if free >= needs else "warn", "Free GPU memory", f"{free} MB, speech needs about {needs} MB")
    if (total := llm.total_gpu_mb()) is not None:
        ui.result("pending", "Suggested setup", llm.setups(total)[0].name.lower() + f", for {total / 1024:.0f} GB")
    host = args.host or os.environ.get("HOST") or "127.0.0.1"
    port = args.port or int(os.environ.get("PORT") or 8100)
    running = next((url for url in (address(host, port), address(host, port, True)) if healthy(url)), None)
    if running:
        report("done", "Service", f"running at {running}")
    elif try_bind(host, port):
        report("failed", "Service", f"not running, and port {port} is in use")
    else:
        ui.result("pending", "Service", f"not running, port {port} is free")
    key = os.environ.get("LLM_API_KEY", "").strip()
    studio = llm.Studio(args.studio_url or llm.STUDIO_URL, key, args.gpu_layers)  # None: either placement
    server = args.llm_url or os.environ.get("LLM_URL", "")
    try:
        if server:
            report("done", "Language model server", f"{len(llm.models(llm.clean_url(server), key))} models at {server}")
        elif not key:
            ui.result("skipped", "Unsloth Studio", "set LLM_API_KEY to check it")
        else:
            studio.refresh()
            report("done", "Unsloth Studio", f"{studio.url}, {studio.loaded or 'no model loaded'}")
            report("done" if studio.ready() else "warn", "Model settings",
                   "as recommended" if studio.ready() else "differ from the recommended ones, which start sets")
    except TermError as exc:
        report("failed", "Language model", str(exc))
    ui.out()
    ui.out(term.summary(counts["done"], 0, counts["warn"], counts["failed"], mode=ui.mode_out, ascii=ui.ascii_out))
    return 1 if counts["failed"] else 0


def clean(ui: UI, args):
    if not ROOT.exists():
        ui.result("skipped", "Nothing to remove", str(ROOT))
        return
    runtime.check_ours()
    if needs_answer(ui, args, "--yes", "Deleting needs a confirmation"):
        ui.note(str(ROOT))
        if not ui.confirm(f"Delete {ROOT.name} with all packages and speech models?"):
            raise TermError("Nothing was deleted", "it was not confirmed")
        ui.ask(f"Type {ROOT.name} to delete it permanently:", check=lambda text: _same(text, ROOT.name))
    with ui.step("Removing files…") as step:
        runtime.remove()
        step.done("Removed files", str(ROOT))


def _same(text: str, wanted: str) -> str:
    if text != wanted:
        raise TermError("Nothing was deleted", "the name did not match")
    return text


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise TermError("Could not read the command", message, f"{COMMAND} --help")


def parse(argv: list[str]):
    p = Parser(prog=COMMAND, add_help=False, allow_abbrev=False)
    p.add_argument("command", nargs="?", default="start")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--studio-url")
    p.add_argument("--llm-url")
    p.add_argument("--model")
    p.add_argument("--gpu-layers", type=int)
    p.add_argument("--hearing", choices=list(llm.HEARING))
    for flag in ("--replace", "--yes", "--debug", "--ascii", "--version"):
        p.add_argument(flag, action="store_true")
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("--color", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--https", action=argparse.BooleanOptionalAction, default=None)
    args, unknown = p.parse_known_args(argv)
    flags = [flag for action in p._actions for flag in action.option_strings]
    if unknown:
        args.unknown, args.known = unknown[0], flags
    elif args.command not in COMMANDS:
        args.unknown, args.known = args.command, list(COMMANDS)
    else:
        args.unknown = None
    return args


HELP = f"""COMMANDS
""" + "".join(term.kv_line(name, about) + "\n" for name, about in COMMANDS.items()) + "\nFLAGS\n" + "".join(
    term.kv_line(flag, about) + "\n" for flag, about in (
        ("--host ADDRESS", "where to listen: 127.0.0.1, 0.0.0.0 or an address of this computer"),
        ("--port NUMBER", "port to listen on, normally 8100"),
        ("--https, --no-https", "encrypt with a certificate made on this computer, or not"),
        ("--studio-url URL", f"use Unsloth Studio there, normally {llm.STUDIO_URL}"),
        ("--llm-url URL", "use another OpenAI-compatible server, including /v1"),
        ("--model NAME", "model to use on that other server"),
        ("--hearing fast|accurate", "small or medium speech recogniser, normally suggested from the GPU's memory"),
        ("--gpu-layers NUMBER", "language model layers on the GPU: 99 for all, 0 for none"),
        ("--replace", "let Studio unload another model"),
        ("--yes", "ask nothing and use the defaults"),
        ("--debug", "show the full output and stack traces"),
        ("--ascii, --no-color", "plain glyphs, no colour"))) + "\nKEYS\n" + "".join(
    term.kv_line(name, about) + "\n" for name, about in (
        ("VOICE_API_KEY", "key that callers of the voice service must send"),
        ("LLM_API_KEY", "key for Unsloth Studio or the other server")))


def main(argv: list[str]) -> int:
    debug = "--debug" in argv
    ui = UI(debug=debug, ascii="--ascii" in argv, color=False if "--no-color" in argv else True if "--color" in argv else None)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        args = parse(argv)
        if args.unknown:
            near = difflib.get_close_matches(args.unknown, args.known, 1)
            kind = "flag" if args.unknown.startswith("-") else "command"
            if not near:
                raise TermError(f"Unknown {kind} {args.unknown}", "", f"{COMMAND} --help")
            ui.line("failed", f"Unknown {kind} {args.unknown}")
            ui.err(f"    {ui.paint('Did you mean', 'prompt')} {near[0]}{ui.paint('?', 'prompt')}")
            return 2
        if args.version:
            ui.out(term.lockup("roboemot", VERSION, ui.mode_out))
            return 0
        ui.header("roboemot", VERSION, ABOUT, compact=args.command in ("check", "clean") and not args.help)
        if args.help:
            ui.out(HELP.rstrip())
            return 0
        if args.command == "setup":
            setup(ui, args, ask=False)
            ui.err(term.next_line(COMMAND, mode=ui.mode))
            return 0
        return {"start": start, "check": check, "clean": clean}[args.command](ui, args) or 0
    except KeyboardInterrupt:
        ui.err()
        ui.line("skipped", "Cancelled")
        return 130
    except EOFError:
        ui.err()
        ui.problem(TermError("No answer was given", "input ended"))
        return 1
    except TermError as exc:
        if debug and exc.__cause__:
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        ui.problem(exc)
    except Exception as exc:
        if debug:
            traceback.print_exc()
        ui.problem(TermError("Something unexpected went wrong", f"{type(exc).__name__}: {exc}", f"{COMMAND} --debug"))
    if "--yes" not in argv:
        ui.wait_for_enter()  # a window opened just for this script would close before anyone can read the error
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
