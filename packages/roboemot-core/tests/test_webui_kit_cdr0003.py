"""CDR-0003: kit 0.46.0 with motion.js, and the product mark in the header (SPEC 12).

The fx.js and page-title tests run the served scripts in plain Node (no npm packages).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from roboemot.config.schema import RoboEmotConfig
from roboemot.diagnostics import Diagnostics
from roboemot.webui import make_server
from roboemot.webui import server as server_module
from test_webui import PIN, Client, FakeService

ROOT = Path(__file__).resolve().parents[3]
STATIC = server_module.STATIC_DIR
VENDOR = server_module.VENDOR_DIR
ROUTE = server_module.VENDOR_ROUTE

VERSION = "0.46.0"
INTEGRITY = (
    "sha512-fI20j7IE8BsemLY4fz1Ixih33QmyZ/W7P6IqElyhcv/KVmx25GgkRHjt4cm"
    "7HqTGGbHBACrg8sOd11yhTJHbxA=="
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def _sync_script():
    spec = importlib.util.spec_from_file_location(
        "sync_ui_kit_cdr0003", ROOT / "scripts/sync_ui_kit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest() -> dict:
    return json.loads((VENDOR / "VENDORED.json").read_text())


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg = RoboEmotConfig(webui={"bind": "127.0.0.1", "port": 0})
    srv = make_server(FakeService(), Diagnostics(), cfg, tmp_path_factory.mktemp("kit0003"))
    srv.set_pin(PIN)
    srv.start()
    yield Client(srv.port)
    srv.stop()


# ------------------------------------------------------------------ the vendored kit


def test_pin_manifest_and_package_are_the_new_release(capsys):
    sync = _sync_script()
    manifest = _manifest()
    assert sync.UI_KIT_VERSION == VERSION
    assert sync.UI_KIT_INTEGRITY == INTEGRITY
    assert manifest["version"] == VERSION
    assert manifest["integrity"] == INTEGRITY
    assert json.loads((VENDOR / "package.json").read_text())["version"] == VERSION
    assert sync.check() == 0, capsys.readouterr().out


def test_motion_js_is_vendored_and_served(client):
    assert "motion.js" in _sync_script().FILES
    files = _manifest()["files"]
    assert "motion.js" in files
    resp = client.request("GET", ROUTE + "motion.js")
    assert resp.status == 200
    assert resp.headers["Content-Type"].startswith("text/javascript")
    assert resp.headers["ETag"] == f'"{files["motion.js"]}"'
    assert hashlib.sha256(resp.body).hexdigest() == files["motion.js"]


def test_every_relative_import_resolves_with_motion_js_vendored():
    files = _manifest()["files"]
    assert "motion.js" in files
    # `from "./x"`, `import("./x")` and the side-effect form `import "./x"`
    pattern = re.compile(r"""(?:\bfrom\s*|\bimport\s*\(?\s*)["'](\.\.?/[^"']+)["']""")
    for name in files:
        if name.endswith(".js"):
            for target in pattern.findall((VENDOR / name).read_text()):
                resolved = ((VENDOR / name).parent / target).resolve()
                assert resolved.is_file(), (name, target)
                assert resolved.relative_to(VENDOR.resolve()).as_posix() in files, (name, target)


# ------------------------------------------------------------------ fx.js and the motion module

# Runs fx.js beside stub kit modules. argv: trigger ("idle" or "load"), expect motion, expect mount.
DRIVER = """
const [trigger, wantMotion, wantMount] = process.argv.slice(2);
const queued = [];
globalThis.window = {
  addEventListener(type, fn) { if (type === "load") queued.push(fn); },
};
if (trigger === "idle") window.requestIdleCallback = (fn) => { queued.push(fn); };
await import("./fx.js");
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
await sleep(100);
const out = { nullBefore: window.roboemotMotion === null, mountedBefore: !!globalThis.mounted };
queued[0]();
const done = () => (wantMotion !== "1" || window.roboemotMotion) &&
  (wantMount !== "1" || globalThis.mounted);
for (let i = 0; i < 500 && !done(); i++) await sleep(10);
await sleep(100); // lets a load that failed settle too
out.mounted = !!globalThis.mounted;
out.nullAfter = window.roboemotMotion === null;
out.isModule = wantMotion === "1" &&
  window.roboemotMotion === (await import("./vendor/sondalab-ui-kit/motion.js"));
console.log(JSON.stringify(out));
"""

EFFECTS_OK = "export function mount() { globalThis.mounted = true; }\nexport function burst() {}\n"
EFFECTS_MOUNT_THROWS = (
    'export function mount() { throw new Error("no mount"); }\nexport function burst() {}\n'
)
MOTION_OK = 'export const marker = "motion-stub";\n'


def _run_node(folder: Path, *args: str) -> dict:
    proc = subprocess.run(
        [NODE, "driver.mjs", *args], cwd=folder, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_fx(
    tmp_path: Path,
    *,
    effects: str | None = EFFECTS_OK,
    motion: str | None = MOTION_OK,
    trigger: str = "idle",
    want_mount: bool = True,
) -> dict:
    kit = tmp_path / "vendor/sondalab-ui-kit"
    kit.mkdir(parents=True)
    (tmp_path / "package.json").write_text('{"type": "module"}')
    shutil.copy(STATIC / "fx.js", tmp_path / "fx.js")
    (tmp_path / "driver.mjs").write_text(DRIVER)
    for name, body in (("effects.js", effects), ("motion.js", motion)):
        if body is not None:  # None: the import of this module fails
            (kit / name).write_text(body)
    return _run_node(tmp_path, trigger, str(int(motion is not None)), str(int(want_mount)))


@needs_node
def test_motion_is_null_until_the_idle_step(tmp_path):
    out = _run_fx(tmp_path)
    assert out["nullBefore"], "window.roboemotMotion must be null, not undefined"
    assert not out["mountedBefore"]


@needs_node
@pytest.mark.parametrize("trigger", ["idle", "load"])
def test_the_idle_step_exposes_motion_and_mounts_the_effects(tmp_path, trigger):
    out = _run_fx(tmp_path, trigger=trigger)
    assert out["isModule"]
    assert out["mounted"]


@needs_node
def test_a_failed_motion_import_leaves_null_and_the_effects_mounted(tmp_path):
    out = _run_fx(tmp_path, motion=None)
    assert out["nullBefore"] and out["nullAfter"]
    assert out["mounted"]


@needs_node
@pytest.mark.parametrize(
    "effects", [None, EFFECTS_MOUNT_THROWS], ids=["import-fails", "mount-throws"]
)
def test_failed_effects_still_expose_motion(tmp_path, effects):
    out = _run_fx(tmp_path, effects=effects, want_mount=False)
    assert out["isModule"]
    assert not out["mounted"]


# ------------------------------------------------------------------ the header mark

_VOID = {"meta", "link", "br", "img", "input", "hr", "source"}


class _Tree(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.root = {"tag": "#root", "attrs": {}, "children": []}
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": {k: v or "" for k, v in attrs}, "children": []}
        self.stack[-1]["children"].append(node)
        if tag not in _VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if tag not in _VOID:
            assert self.stack.pop()["tag"] == tag, f"unbalanced </{tag}>"

    def handle_data(self, data):
        self.stack[-1]["children"].append(data)


def _tree() -> dict:
    parser = _Tree()
    parser.feed((STATIC / "index.html").read_text())
    return parser.root


def _elements(node: dict):
    for child in node["children"]:
        if isinstance(child, dict):
            yield child
            yield from _elements(child)


def _with_class(node: dict, name: str) -> list[dict]:
    return [e for e in _elements(node) if name in e["attrs"].get("class", "").split()]


def test_the_h1_holds_the_title_and_the_dot_inside_the_mark():
    root = _tree()
    headings = [e for e in _elements(root) if e["tag"] == "h1"]
    assert len(headings) == 1
    h1 = headings[0]
    assert "id" not in h1["attrs"]
    marks = _with_class(h1, "sl-header__mark")
    assert len(marks) == 1
    children = [c for c in marks[0]["children"] if isinstance(c, dict)]
    assert len(children) == 2
    title, dot = children
    assert title["attrs"].get("id") == "title"
    assert title["children"] == ["RoboEmot"]
    assert "sl-header__dot" in dot["attrs"].get("class", "").split()
    assert dot["attrs"].get("aria-hidden") == "true"
    assert [e["attrs"].get("id") for e in _elements(root)].count("title") == 1


# Runs app.js's own applyStrings() on the served markup; setting textContent drops the children,
# as in a browser.
TITLE_DRIVER = """
class El {
  constructor(d) {
    this.attrs = d.attrs;
    this.children = d.children.map((c) => (typeof c === "string" ? c : new El(c)));
  }
  get textContent() {
    return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(v) { this.children = [String(v)]; }
  *all() {
    yield this;
    for (const c of this.children) if (typeof c !== "string") yield* c.all();
  }
}
const root = new El(TREE);
const find = (test) => [...root.all()].find(test);
const hasClass = (name) => (e) => (e.attrs.class || "").split(" ").includes(name);
const document = {
  documentElement: {},
  getElementById: (id) => find((e) => e.attrs.id === id),
};
const state = {};
const t = (key) => state.strings[key];
const themeControl = () => {};
APPLY
applyStrings({ language: "it", strings: { title: "Titolo tradotto" } });
const header = find(hasClass("sl-header"));
console.log(JSON.stringify({
  title: document.getElementById("title").textContent,
  dots: [...header.all()].filter(hasClass("sl-header__dot")).length,
}));
"""


@needs_node
def test_the_translated_title_keeps_the_dot(tmp_path):
    js = (STATIC / "app.js").read_text()
    apply = js[js.index("function applyStrings(") :].split("\n}\n", 1)[0] + "\n}\n"
    driver = TITLE_DRIVER.replace("TREE", json.dumps(_tree())).replace("APPLY", apply)
    (tmp_path / "driver.mjs").write_text(driver)
    out = _run_node(tmp_path)
    assert out == {"title": "Titolo tradotto", "dots": 1}


def test_the_header_heading_inherits_the_font_at_line_height_one():
    css = re.sub(r"/\*.*?\*/", "", (STATIC / "style.css").read_text(), flags=re.S)
    rules = re.findall(r"(?m)^\s*\.top h1\s*\{([^}]*)\}", css)
    assert len(rules) == 1
    pairs = [
        tuple(part.strip() for part in decl.split(":", 1))
        for decl in rules[0].split(";")
        if decl.strip()
    ]
    declared = dict(pairs)
    assert declared.get("flex") == "1"
    assert declared.get("margin") == "0"
    assert declared.get("font") == "inherit"
    assert declared.get("line-height") == "1"
    # the `font` shorthand resets line-height, so line-height has to come after it
    names = [name for name, _ in pairs]
    assert names.index("line-height") > names.index("font")
