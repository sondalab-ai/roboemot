"""Command line: ``roboemot config {validate,schema,dump}``, ``roboemot manifest check``,
``roboemot discover``, ``roboemot debug``, ``roboemot models {list,fetch}`` and
``roboemot llm check``, ``roboemot realtime check``, ``roboemot secrets {set,remove,list}`` and
``roboemot voice sample``."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import httpx
import yaml

from .config import ConfigError, ConfigStack, GuardrailError, RoboEmotConfig
from .redact import scrub_text

MB = 1e6  # model sizes as the README and the manifests state them

HTTP_CLIENT_FACTORY: Callable[[], httpx.AsyncClient] | None = None  # tests inject a transport
PIPER_SCRIPT: Path | None = None  # tests inject a fake Piper worker


def _stack(args: argparse.Namespace) -> ConfigStack:
    return ConfigStack.from_files(
        defaults=Path(args.defaults) if args.defaults else None,
        preset=args.preset,
        preset_dirs=[Path(p) for p in args.preset_dir],
        app=Path(args.app) if args.app else None,
    )


def _stack_with_manifest(args: argparse.Namespace) -> ConfigStack:
    """``_stack`` for a command with ``_add_manifest_args``: with ``--manifest``, that robot's
    behaviour block too (config layer 2: its voice pitch, its body prompt). Only the block is
    used: nothing moves, so no platform is loaded for its body yaw."""
    stack = _stack(args)
    if args.manifest:
        from .affect.clips import load_clip_library
        from .manifest import load_manifest

        m = load_manifest(Path(args.manifest), allow_unmeasured_dynamics=args.dev)
        stack.set_manifest_behaviour(
            m.model.behaviour, m.channels, load_clip_library(m), body_yaw=None
        )
    return stack


def _add_manifest_args(parser: argparse.ArgumentParser, what: str) -> None:
    """``--manifest`` and ``--dev`` for a command that reads the robot's behaviour block."""
    parser.add_argument("--manifest", help=f"robot manifest whose behaviour layer applies ({what})")
    parser.add_argument(
        "--dev", action="store_true", help="accept a manifest with unmeasured dynamics"
    )


def _discover(args: argparse.Namespace) -> int:
    """List robots answering on the LAN, matched to the manifests in ``--manifest-dir``."""
    from . import discovery

    hints = discovery.load_hints(sorted(Path(args.manifest_dir).glob("*.yaml")))
    timeout = args.timeout if args.timeout is not None else discovery.DEFAULT_TIMEOUT_S
    found = discovery.discover(hints, timeout)
    if args.json:
        rows = [{"manifest": f.manifest_id, "address": f.address} | asdict(f.record) for f in found]
        print(json.dumps(rows, indent=2))
    elif not found:
        looked_for = ", ".join(h.id for h in hints) or "no manifest declares discovery"
        print(f"no robot found ({looked_for})")
    for f in [] if args.json else found:
        r = f.record
        print(f"{r.name}  {f.manifest_id}  {f.address}:{r.port}  ({r.host})")
    return 0 if found else 1


def _debug(args: argparse.Namespace) -> int:
    """Print the debug report (SPEC 12A, Diagnostics) for this machine and its robot."""
    from . import diagnostics
    from .diagnostics.system import local_sources

    host, port, robot = args.host, args.port, args.robot
    if args.discover:
        from . import discovery

        hints = discovery.load_hints(sorted(Path(args.manifest_dir).glob("*.yaml")))
        found = discovery.discover(hints)
        if not found:
            raise RuntimeError("no robot found on the LAN")
        host, port, robot = found[0].address, found[0].record.port, robot or found[0].manifest_id
    installed = diagnostics.installed_platforms()
    if robot is None and len(installed) == 1:
        robot = installed[0]
    target = diagnostics.Target(host, port)
    notes, sources = [], []
    if target.remote:
        notes.append(
            f"system, temperatures and battery describe the machine that runs this command, "
            f"so they are left out for the remote robot {host}; run `roboemot debug` on the "
            f"robot (e.g. over ssh) to include them"
        )
    else:
        sources += local_sources(process_match=args.process)
    if robot is None:
        notes.append(f"no robot selected (--robot); installed platforms: {installed or 'none'}")
    else:
        sources += diagnostics.platform_sources(robot, target)
    timeout = args.timeout if args.timeout is not None else diagnostics.SECTION_TIMEOUT_S
    report = diagnostics.collect(sources, timeout_s=timeout, notes=notes)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(diagnostics.render_text(report))
    return 0 if all(s["ok"] for s in report["sections"].values()) else 1


def _models(args: argparse.Namespace) -> int:
    """List the vision and voice models and their state, or download them with sha256 checks."""
    from .vision import models
    from .voice import models as voice_models

    cfg = _stack(args).effective()
    vision_root = models.models_dir(args.cache_dir or cfg.vision.models_dir, cfg.data_dir)
    voice_root = voice_models.models_dir(args.voice_dir or cfg.voice.models_dir, cfg.data_dir)
    groups = [
        (models.load_manifest(), vision_root, models.MANIFEST),
        (voice_models.load_manifest(), voice_root, voice_models.MANIFEST),
    ]
    if args.action == "list":
        for specs, root, _ in groups:
            rows = [
                (s.name, s.role, s.licence, models.status(s, root, verify=args.verify))
                for s in specs.values()
            ]
            widths = [max(len(r[i]) for r in rows) for i in range(3)]
            for name, role, licence, state in rows:
                print(f"{name:{widths[0]}}  {role:{widths[1]}}  {licence:{widths[2]}}  {state}")
            print(f"folder: {root}")
        for path, size in models.retired_on_disk(vision_root):
            print(
                f"retired, unused: {path} ({size / MB:.1f} MB); run `roboemot models prune` "
                "to delete it"
            )
        legacy = models.legacy_dir()
        if vision_root != legacy and legacy.is_dir() and any(legacy.iterdir()):
            print(
                f"note: weights also exist in the old default folder {legacy}; move them to "
                f"{vision_root} or set ROBOEMOT_MODELS_DIR (the default moved under the data "
                f"folder)"
            )
        return 0
    if args.action == "prune":
        removed = models.prune_retired(vision_root)
        if args.sources:
            removed += models.prune_sources(vision_root)
        for path in removed:
            print(f"deleted    {path}")
        print(f"{len(removed)} file(s) deleted from {vision_root}")
        return 0
    wanted = set(args.names)
    if args.all:
        wanted |= {n for specs, _, _ in groups for n in specs}
    if args.voice:
        wanted |= set(groups[1][0])
    if not wanted:
        raise ValueError(
            "name the models to fetch (see `roboemot models list`) or pass --all or --voice"
        )
    known = {n for specs, _, _ in groups for n in specs}
    if wanted - known:
        raise models.ModelError(
            f"unknown model(s) {sorted(wanted - known)}; known: {sorted(known)}"
        )
    for specs, root, manifest in groups:
        names = [n for n in specs if n in wanted]
        if not names:
            continue
        report = models.fetch(names, root, requantize=args.requantize, manifest=manifest)
        for path, outcome in report.files.items():
            print(f"{outcome:10} {root / path}")
    return 0


def _llm(args: argparse.Namespace) -> int:
    """Run the conformance test (SPEC 8) against one configured route; exit 1 on any failure."""
    from .llm.conformance import check_route
    from .secret_store import SecretStore

    cfg = _stack_with_manifest(args).effective()
    route = next((r for r in cfg.llm_routes if r.name == args.route), None)
    if route is None:
        known = ", ".join(r.name for r in cfg.llm_routes) or "none configured"
        raise ValueError(f"no route named {args.route!r} (llm_routes: {known})")
    if route.kind == "realtime":
        raise ValueError(
            f"route {route.name} is a realtime route: the chat checks do not apply; run "
            f"`roboemot realtime check {route.name}`"
        )

    if cfg.privacy.pseudonyms_to_cloud:
        print(
            "warning: pseudonyms are on, but the CLI does not read the registry; on a route "
            "that is not local the check sends a system prompt built from the library's default "
            "config instead of yours (persona, register, rules, mood labels; no registry names "
            "are in them)",
            file=sys.stderr,
        )

    async def run():
        return await asyncio.wait_for(
            check_route(
                route,
                cfg.safety,
                settings=cfg.llm_check,
                config=cfg,
                secrets=SecretStore.for_data_dir(cfg.data_dir).get,
                http_client_factory=HTTP_CLIENT_FACTORY,
            ),
            cfg.llm_check.deadline_s,
        )

    try:
        report = asyncio.run(run())
    except TimeoutError as exc:
        raise RuntimeError(f"check did not finish in {cfg.llm_check.deadline_s:g} s") from exc
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for c in report.checks:
            print(f"{c.status:5} {c.name:20} {c.reason}")
        print(f"route {report.route} ({report.model}): {'ok' if report.ok else 'FAILED'}")
    return 0 if report.ok else 1


REPORT_FIELDS = (
    "mode",
    "allocator_host",
    "connect_host",
    "header_to_connect_host",
    "platform_id_sent",
    "update_seen",
    "first_audio_ms",
    "item_delete",
    "charged",
    "failure",
    "protocol",
    "setup_ms",
    "close_code",
    "tools_sent",
    "usage_reported",
    "service_version",
    "service_voice",
    "service_features",
    "service_llm_local",
    "certificate_sha256",
)
# printed for a voice_service route only (None on every other protocol)
SERVICE_FIELDS = REPORT_FIELDS[-5:]
# no meaning for a voice_service route: no allocator, no turn, no item delete, no charge
NOT_FOR_SERVICE = (
    "allocator_host",
    "platform_id_sent",
    "first_audio_ms",
    "item_delete",
    "charged",
    "tools_sent",
    "usage_reported",
)


def _realtime_robot(args: argparse.Namespace) -> str:
    """``--robot``, else the only robot that registers a realtime session provider, else ""."""
    if args.robot:
        return str(args.robot)
    from importlib.metadata import entry_points

    from .realtime.session import ENTRY_POINT_GROUP

    names = {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)}
    return names.pop() if len(names) == 1 else ""


def _realtime(args: argparse.Namespace) -> int:
    """Check one ``kind: realtime`` route (SPEC 8, Realtime speech route): connect,
    ``session.updated``, one text turn's first audio, the item delete (a ``voice_service``
    route: ``hello`` and ``ready`` only, with the service's facts); exit 1 on any failure."""
    from .llm.router import Router
    from .realtime.check import check_realtime_route
    from .realtime.route import select_provider
    from .realtime.session import DIRECT_ONLY, VOICE_SERVICE, DirectSession
    from .secret_store import SecretStore

    cfg = _stack_with_manifest(args).effective()
    route = next((r for r in cfg.llm_routes if r.name == args.route), None)
    if route is None:
        known = ", ".join(r.name for r in cfg.llm_routes) or "none configured"
        raise ValueError(f"no route named {args.route!r} (llm_routes: {known})")
    router = Router([route], cfg.safety, secrets=SecretStore.for_data_dir(cfg.data_dir).get)
    # no manifest is loaded here: a provider factory must accept None (SPEC 8, Session providers);
    # a gemini_live or voice_service route never uses one (its key goes to its own origin only)
    direct = route.protocol in DIRECT_ONLY
    provider = DirectSession() if direct else select_provider(cfg, _realtime_robot(args), None)
    report = check_realtime_route(route, cfg, router=router, provider=provider)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ok else 1
    data = report.to_dict()
    service = route.protocol == VOICE_SERVICE
    hidden = NOT_FOR_SERVICE if service else SERVICE_FIELDS
    for name in REPORT_FIELDS:
        if name in hidden:
            continue
        value = data[name]
        if isinstance(value, list):
            value = ", ".join(map(str, value)) or None
        shown = "-" if value is None else (str(value).lower() if isinstance(value, bool) else value)
        print(f"{name:23} {shown}")
    for c in report.checks:
        print(f"{c.status:5} {c.name:22} {c.reason}")
    verdict = report.error or ("ok" if report.ok else "FAILED")
    print(f"route {report.route} ({report.model}): {verdict}")
    return 0 if report.ok else 1


def _voice(args: argparse.Namespace) -> int:
    """Render the sample reply in every mood with the local Piper voice (SPEC 8): no network,
    whatever ``voice.backend`` says."""
    from .voice import models as voice_models
    from .voice.factory import piper_python
    from .voice.piper_backend import WORKER_SCRIPT, PiperBackend, manifest_voice_files
    from .voice.sample import render_samples
    from .voice.tts import TTSError, TTSUnavailable

    cfg = _stack_with_manifest(args).effective()
    root = voice_models.models_dir(args.voice_dir or cfg.voice.models_dir, cfg.data_dir)
    backend = PiperBackend(
        cfg.voice.piper,
        args.python or piper_python(cfg),
        manifest_voice_files(root),
        script=PIPER_SCRIPT or WORKER_SCRIPT,
    )

    async def run():
        try:
            return await render_samples(
                cfg, backend, Path(args.out), language=args.lang, intensity=args.intensity
            )
        finally:
            await backend.aclose()

    try:
        samples = asyncio.run(run())
    except TTSUnavailable as exc:
        raise RuntimeError(
            f"{exc}; fetch the voices with `roboemot models fetch --voice` or pass --voice-dir"
        ) from exc
    except TTSError as exc:
        raise RuntimeError(
            f"{exc}; pass --python <piper-venv>/bin/python (the interpreter that has piper-tts)"
        ) from exc
    for s in samples:
        rates = " ".join(f"{d.rate:.2f}" for d in s.deliveries)
        pitches = " ".join(f"{d.pitch_st:+.1f}" for d in s.deliveries)
        print(f"{s.path}  {s.seconds:.1f} s  rate {rates}  pitch_st {pitches}")
    return 0


def read_secret_value(stdin=None) -> str | None:
    """The value to store: asked twice without echo on a terminal, else the first line of stdin
    (the installer pipes it over SSH). Never an argument. None when the two entries differ."""
    stdin = stdin or sys.stdin
    if stdin.isatty():
        value = getpass.getpass("Secret value: ")
        return value if value == getpass.getpass("Repeat: ") else None
    return stdin.readline().rstrip("\r\n")


def _secrets(args: argparse.Namespace, stdin=None) -> int:
    """Set, remove or list (names only) the secrets of the store (SPEC 8, 12 Data)."""
    from .secret_store import SecretStore, SecretUnavailable

    configured = args.data_dir or _stack(args).effective().data_dir
    store = SecretStore.for_data_dir(configured)
    try:
        if args.action == "list":
            for name in store.names():
                print(name)
            return 0
        if not args.names:
            raise ValueError(f"secrets {args.action} needs a name")
        if args.action == "remove":
            for name in args.names:
                print(f"{'removed' if store.remove(name) else 'not set'}: {name}")
            return 0
        if len(args.names) != 1:
            raise ValueError("secrets set takes exactly one name")
        value = read_secret_value(stdin)
        if value is None:
            raise ValueError("the two entries differ")
        store.set(args.names[0], value)
        print(f"secret {args.names[0]} set")
        return 0
    except SecretUnavailable as exc:
        raise RuntimeError(str(exc)) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="roboemot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    cfg = sub.add_parser("config", help="configuration tools (SPEC 11A)")
    cfg.add_argument("action", choices=["validate", "schema", "dump"])
    cfg.add_argument("--app")
    cfg.add_argument("--defaults")
    cfg.add_argument("--preset")
    cfg.add_argument("--preset-dir", action="append", default=["configs/presets"])

    man = sub.add_parser("manifest", help="robot manifest tools (SPEC 4)")
    man.add_argument("action", choices=["check"])
    man.add_argument("path")
    man.add_argument("--dev", action="store_true", help="allow unmeasured dynamics")

    disc = sub.add_parser("discover", help="find robots on the LAN by mDNS (SPEC 4)")
    disc.add_argument("--manifest-dir", default="configs/manifests")
    disc.add_argument("--timeout", type=float, default=None, help="seconds to listen")
    disc.add_argument("--json", action="store_true")

    dbg = sub.add_parser("debug", help="robot, hardware, resources, system, battery (SPEC 12A)")
    dbg.add_argument("--robot", help="manifest robot.id (default: the only installed platform)")
    dbg.add_argument("--host", help="robot address (default: this machine)")
    dbg.add_argument("--port", type=int, default=None, help="platform API port")
    dbg.add_argument("--discover", action="store_true", help="find the robot by mDNS")
    dbg.add_argument("--manifest-dir", default="configs/manifests")
    dbg.add_argument("--process", default="roboemot", help="command-line match for the app")
    dbg.add_argument("--timeout", type=float, default=None, help="seconds per section")
    dbg.add_argument("--json", action="store_true")

    mod = sub.add_parser(
        "models",
        help="vision and voice model files: list, fetch, prune (delete the files of replaced "
        "models, such as the FairFace pair; on the bench cache that includes files the bench "
        "scripts use) (SPEC 5, 8, 13)",
    )
    mod.add_argument("action", choices=["list", "fetch", "prune"])
    mod.add_argument("names", nargs="*", help="models to fetch (see `list`)")
    mod.add_argument(
        "--all",
        action="store_true",
        help="fetch every vision and voice model (about 0.13 GB of vision and 0.3 GB of voice "
        "models)",
    )
    mod.add_argument("--voice", action="store_true", help="fetch every voice model (about 0.3 GB)")
    mod.add_argument(
        "--requantize",
        action="store_true",
        help="fetch: rebuild quantized files from their sources (none ship today)",
    )
    mod.add_argument(
        "--sources",
        action="store_true",
        help="prune: also delete source files whose quantized files are verified (none ship today)",
    )
    mod.add_argument(
        "--cache-dir", help="models folder (default: vision.models_dir, else the app data folder)"
    )
    mod.add_argument(
        "--voice-dir",
        help="voice models folder (default: voice.models_dir, else the app data folder)",
    )
    mod.add_argument("--verify", action="store_true", help="list: rehash the files (slow)")
    mod.add_argument("--app")
    mod.add_argument("--defaults")
    mod.add_argument("--preset")
    mod.add_argument("--preset-dir", action="append", default=["configs/presets"])

    llm = sub.add_parser("llm", help="LLM route tools (SPEC 8)")
    llm.add_argument("action", choices=["check"])
    llm.add_argument("route", help="route name from llm_routes")
    llm.add_argument("--json", action="store_true")
    llm.add_argument("--app")
    llm.add_argument("--defaults")
    llm.add_argument("--preset")
    llm.add_argument("--preset-dir", action="append", default=["configs/presets"])
    _add_manifest_args(llm, "e.g. the robot's body prompt in the check's system prompt")

    rtc = sub.add_parser(
        "realtime",
        help="realtime speech route tools: `check` connects, waits for session.updated, sends "
        "one text turn (no microphone audio, charged to the route's budget) and deletes its "
        "item; prints the allocator and connect hosts, never a key or URL path (SPEC 8)",
    )
    rtc.add_argument("action", choices=["check"])
    rtc.add_argument("route", help="a kind: realtime route from llm_routes")
    rtc.add_argument(
        "--robot",
        help="manifest robot.id whose session provider platform mode uses (default: the only "
        "robot that registers one)",
    )
    rtc.add_argument("--json", action="store_true")
    rtc.add_argument("--app")
    rtc.add_argument("--defaults")
    rtc.add_argument("--preset")
    rtc.add_argument("--preset-dir", action="append", default=["configs/presets"])
    _add_manifest_args(rtc, "e.g. the robot's body prompt in the session's instructions")

    sec = sub.add_parser(
        "secrets",
        help="API keys for ${secret:name} routes: set (value read from the terminal or stdin, "
        "never an argument), remove, list names (SPEC 8, 12)",
    )
    sec.add_argument("action", choices=["set", "remove", "list"])
    sec.add_argument("names", nargs="*", help="secret name (A-Z a-z 0-9 _ . -)")
    sec.add_argument("--data-dir", help="app data folder (default: data_dir config, env, default)")
    sec.add_argument("--app")
    sec.add_argument("--defaults")
    sec.add_argument("--preset")
    sec.add_argument("--preset-dir", action="append", default=["configs/presets"])

    voice = sub.add_parser(
        "voice",
        help="voice tools: `sample` renders one fixed reply, neutral and in every mood, to WAV "
        "with the local Piper voice and the configured delivery (SPEC 8); needs the Piper "
        "virtualenv and the voice models (`roboemot models fetch --voice`), no network",
    )
    voice.add_argument("action", choices=["sample"])
    voice.add_argument("--out", required=True, help="folder for the WAV files")
    voice.add_argument("--lang", default="it", choices=["it", "en"])
    voice.add_argument(
        "--intensity", type=float, default=0.5, help="affect intensity 0..1 (default 0.5)"
    )
    _add_manifest_args(voice, "e.g. the robot's base pitch")
    voice.add_argument(
        "--python", help="Piper virtualenv interpreter (default: voice.piper.python, else the "
        "app data folder's piper-venv)",
    )  # fmt: skip
    voice.add_argument(
        "--voice-dir",
        help="voice models folder (default: voice.models_dir, else the app data folder)",
    )
    voice.add_argument("--app")
    voice.add_argument("--defaults")
    voice.add_argument("--preset")
    voice.add_argument("--preset-dir", action="append", default=["configs/presets"])

    args = parser.parse_args(argv)
    try:
        if args.cmd == "voice":
            if not 0.0 <= args.intensity <= 1.0:
                raise ValueError("--intensity must be within 0 and 1")
            return _voice(args)
        if args.cmd == "secrets":
            return _secrets(args)
        if args.cmd == "config":
            if args.action == "schema":
                print(json.dumps(RoboEmotConfig.model_json_schema(), indent=2))
                return 0
            effective = _stack(args).effective()
            if args.action == "dump":
                print(yaml.safe_dump(effective.model_dump(mode="json"), sort_keys=False))
            else:
                print("configuration valid")
            return 0
        if args.cmd == "manifest":
            from .manifest import load_manifest

            m = load_manifest(Path(args.path), allow_unmeasured_dynamics=args.dev)
            print(f"manifest {m.robot.id} valid; capabilities: {sorted(m.capabilities())}")
            return 0
        if args.cmd == "discover":
            return _discover(args)
        if args.cmd == "debug":
            return _debug(args)
        if args.cmd == "models":
            return _models(args)
        if args.cmd == "llm":
            return _llm(args)
        if args.cmd == "realtime":
            return _realtime(args)
    except (ConfigError, GuardrailError, ValueError, RuntimeError) as exc:
        print(f"error: {scrub_text(str(exc))}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
