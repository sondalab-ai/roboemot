"""CDR-0007: the loading line shows the kit's thinking matrix (SPEC 12, issue #329).

The tests run the served fx.js, and app.js's own loading code (everything between the TABS table and
DEFAULT_TAB: `viewLoading` and `showTab`), in plain Node on a small DOM built from index.html (no
npm packages).
"""

# ruff: noqa: E501 (the embedded page and DOM scripts are JavaScript, not wrapped as Python)

from __future__ import annotations

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from roboemot.webui import server as server_module

STATIC = server_module.STATIC_DIR
VENDOR = server_module.VENDOR_DIR

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")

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


def _html() -> dict:
    """The <html> element of index.html."""
    parser = _Tree()
    parser.feed((STATIC / "index.html").read_text())
    return next(c for c in parser.root["children"] if isinstance(c, dict))


def _elements(node: dict):
    for child in node["children"]:
        if isinstance(child, dict):
            yield child
            yield from _elements(child)


# ------------------------------------------------------------------ the DOM and the page stubs

# As much of the DOM as the loading line, app.js's loading code and the kit's mountThinking use.
# An unknown selector throws, so it never passes for "not found".
DOM = r"""
const observers = [];
class Text {
  constructor(data) { this.nodeType = 3; this.data = String(data); this.parentNode = null; }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
  get nodeValue() { return this.data; }
  set nodeValue(v) { this.data = String(v); }
  remove() { detach(this); }
}
const detach = (node) => {
  const p = node.parentNode;
  if (p) p.childNodes.splice(p.childNodes.indexOf(node), 1);
  node.parentNode = null;
};
const asNode = (n) => (typeof n === "string" ? new Text(n) : n);
const notify = (node, name) => {
  for (const o of observers) {
    if (!o.options || !o.options.attributes) continue;
    if (o.options.attributeFilter && !o.options.attributeFilter.includes(name)) continue;
    if (o.target !== node && !(o.options.subtree && o.target.contains(node))) continue;
    if (o.pending) continue;
    o.pending = true;
    queueMicrotask(() => { o.pending = false; if (o.options) o.callback([], o); });
  }
};
class MutationObserver {
  constructor(callback) { this.callback = callback; observers.push(this); }
  observe(target, options) { this.target = target; this.options = options; }
  disconnect() { this.options = null; }
  takeRecords() { return []; }
}
class Element {
  constructor(tag, doc) {
    this.nodeType = 1;
    this.localName = tag;
    this.tagName = tag.toUpperCase();
    this.ownerDocument = doc;
    this.attrs = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
  }
  getAttribute(n) { return this.attrs.has(n) ? this.attrs.get(n) : null; }
  hasAttribute(n) { return this.attrs.has(n); }
  setAttribute(n, v) { this.attrs.set(n, String(v)); notify(this, n); }
  removeAttribute(n) { if (this.attrs.delete(n)) notify(this, n); }
  toggleAttribute(n, force) {
    const on = force === undefined ? !this.attrs.has(n) : !!force;
    if (on && !this.attrs.has(n)) this.setAttribute(n, "");
    if (!on) this.removeAttribute(n);
    return on;
  }
  get id() { return this.getAttribute("id") || ""; }
  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(v) { this.toggleAttribute("hidden", !!v); }
  get ariaBusy() { return this.getAttribute("aria-busy"); }
  set ariaBusy(v) { if (v === null) this.removeAttribute("aria-busy"); else this.setAttribute("aria-busy", v); }
  get className() { return this.getAttribute("class") || ""; }
  set className(v) { this.setAttribute("class", v); }
  get classList() {
    const list = () => this.className.split(/\s+/).filter(Boolean);
    const has = (c) => list().includes(c);
    const add = (c) => { if (!has(c)) this.className = [...list(), c].join(" "); };
    const remove = (c) => { this.className = list().filter((x) => x !== c).join(" "); };
    const toggle = (c, force) => {
      const on = force === undefined ? !has(c) : !!force;
      (on ? add : remove)(c);
      return on;
    };
    return { contains: has, add, remove, toggle };
  }
  get parentElement() { return this.parentNode; }
  get children() { return this.childNodes.filter((c) => c.nodeType === 1); }
  get childElementCount() { return this.children.length; }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes.at(-1) || null; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children.at(-1) || null; }
  hasChildNodes() { return this.childNodes.length > 0; }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(v) {
    for (const c of [...this.childNodes]) detach(c);
    if (String(v) !== "") this.append(String(v));
  }
  insertBefore(node, ref) {
    detach(node);
    const at = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    this.childNodes.splice(at, 0, node);
    node.parentNode = this;
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  append(...nodes) { for (const n of nodes) this.appendChild(asNode(n)); }
  prepend(...nodes) {
    const ref = this.firstChild;
    for (const n of nodes) this.insertBefore(asNode(n), ref);
  }
  replaceChildren(...nodes) {
    for (const c of [...this.childNodes]) detach(c);
    this.append(...nodes);
  }
  remove() { detach(this); }
  contains(node) {
    for (let n = node; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
  matches(selector, scope = this) {
    return split(selector, ",").some((s) => matchComplex(this, s.trim(), scope));
  }
  closest(selector) {
    for (let n = this; n; n = n.parentNode) if (n.matches(selector, this)) return n;
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (n) => {
      for (const c of n.children) {
        if (c.matches(selector, this)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  getElementsByTagName(tag) { return this.querySelectorAll(tag); }
}
// Splits a selector at `sep`, but not inside brackets or parentheses.
function split(text, sep) {
  const parts = [""];
  let depth = 0;
  for (const ch of text) {
    if (ch === "[" || ch === "(") depth++;
    if (ch === "]" || ch === ")") depth--;
    if (ch === sep && depth === 0) parts.push("");
    else parts[parts.length - 1] += ch;
  }
  return parts;
}
function matchComplex(el, selector, scope) {
  const words = split(selector.replace(/\s*>\s*/g, " > "), " ").filter(Boolean);
  const walk = (node, i) => {
    if (!matchCompound(node, words[i], scope)) return false;
    if (i === 0) return true;
    if (words[i - 1] === ">") return !!node.parentNode && walk(node.parentNode, i - 2);
    for (let p = node.parentNode; p; p = p.parentNode) if (walk(p, i - 1)) return true;
    return false;
  };
  return walk(el, words.length - 1);
}
function matchCompound(el, compound, scope) {
  const part = /^(?:(\*)|([a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]|:not\(([^()]*)\)|:(scope|first-child|last-child|first-of-type|last-of-type))/;
  let rest = compound;
  while (rest) {
    const m = part.exec(rest);
    if (!m) throw new Error("unsupported selector: " + compound);
    const [all, star, tag, id, cls, attr, value, not, pseudo] = m;
    rest = rest.slice(all.length);
    const peers = el.parentNode ? el.parentNode.children : [el];
    const typed = peers.filter((p) => p.localName === el.localName);
    const ok = star ? true
      : tag ? el.localName === tag.toLowerCase()
      : id ? el.id === id
      : cls ? el.classList.contains(cls)
      : attr ? el.hasAttribute(attr) && (value === undefined || el.getAttribute(attr) === value)
      : not !== undefined ? !el.matches(not, scope)
      : pseudo === "scope" ? el === scope
      : pseudo === "first-child" ? peers[0] === el
      : pseudo === "last-child" ? peers.at(-1) === el
      : pseudo === "first-of-type" ? typed[0] === el
      : typed.at(-1) === el;
    if (!ok) return false;
  }
  return true;
}
const doc = {
  title: "",
  createElement: (tag) => new Element(tag, doc),
  createTextNode: (data) => new Text(data),
  getElementById: (id) => doc.documentElement.querySelector("#" + id),
  querySelector: (s) => doc.documentElement.querySelector(s),
  querySelectorAll: (s) => doc.documentElement.querySelectorAll(s),
};
const build = (d) => {
  const node = new Element(d.tag, doc);
  for (const [k, v] of Object.entries(d.attrs)) node.attrs.set(k, v);
  for (const c of d.children) node.appendChild(typeof c === "string" ? new Text(c) : build(c));
  return node;
};
doc.documentElement = build(TREE);
"""

DRIVER = (
    DOM
    + r"""
const queued = [];
globalThis.document = doc;
globalThis.MutationObserver = MutationObserver;
globalThis.window = {
  document: doc,
  MutationObserver,
  addEventListener(type, fn) { if (type === "load") queued.push(fn); },
  requestIdleCallback(fn) { queued.push(fn); },
};
doc.defaultView = window;

// what app.js's showTab() and viewLoading() use from the rest of the page
const state = { tab: null };
const t = (key) => (key === "loading" ? "Loading..." : key);
const stopPolling = () => {};
const newView = () => {};
const notice = () => {};
const pollForget = () => {};
const focusReturn = { spot: null };
const tabButtons = () => [];
const selectedTab = () => null;
const tabRove = () => {};
const history = { replaceState() {} };
const TABS = {};
let finish = () => {};
const guardedView = () => new Promise((resolve) => { finish = resolve; });
let views = 0;
const viewToken = () => { const mine = ++views; return () => mine === views; };

SHELL

const tick = () => new Promise((resolve) => setTimeout(resolve, 20));
const line = doc.getElementById("view-loading");
const view = doc.getElementById("view");
const span = line.querySelector("span"); // the text span of the markup, before any matrix
const snap = () => {
  const matrices = line.children.filter((c) => c.classList.contains("sl-thinking__matrix"));
  return {
    hidden: line.hidden,
    text: line.textContent,
    spanText: span && span.parentNode === line ? span.textContent : null,
    busy: line.getAttribute("aria-busy"),
    viewBusy: view.getAttribute("aria-busy"),
    matrices: matrices.length,
    cells: matrices.reduce((n, m) => n + m.querySelectorAll(".sl-thinking__cell").length, 0),
  };
};
const startTab = async (name) => { showTab(name); await tick(); };
const drawTab = async () => { view.append(doc.createElement("section")); finish(); await tick(); };
const failTab = async () => { finish(); await tick(); };
// the browser's idle step, in which fx.js loads the kit
const idle = async () => {
  await import("./fx.js");
  await queued[0]();
  await tick();
};
const out = {};

BODY

console.log(JSON.stringify(out));
process.exit(0);
"""
)

EFFECTS = "export function mount() { globalThis.mounted = true; }\nexport function burst() {}\n"
MOTION_STUB = """
globalThis.thinking = [];
export function mountThinking(el) { globalThis.thinking.push(el); return () => {}; }
"""
MOTION_THROWS = """
globalThis.thinking = [];
export function mountThinking(el) { globalThis.thinking.push(el); throw new Error("no matrix"); }
"""
REAL_KIT = "real"  # the vendored motion.js and what it imports


def _loading_code() -> str:
    js = (STATIC / "app.js").read_text()
    start = js.index("\n};\n", js.index("const TABS = {")) + len("\n};\n")
    return js[start : js.index("const DEFAULT_TAB")]


def _run(tmp_path: Path, body: str, *, motion: str | None = None) -> dict:
    """Runs `body` in the page; `motion` is the motion module (None: its import fails)."""
    kit = tmp_path / "vendor/sondalab-ui-kit"
    if motion == REAL_KIT:
        shutil.copytree(VENDOR, kit)
    else:
        kit.mkdir(parents=True)
        if motion is not None:
            (kit / "motion.js").write_text(motion)
    (kit / "effects.js").write_text(EFFECTS)
    (kit / "package.json").write_text('{"type": "module"}')
    (tmp_path / "package.json").write_text('{"type": "module"}')
    shutil.copy(STATIC / "fx.js", tmp_path / "fx.js")
    driver = (
        DRIVER.replace("TREE", json.dumps(_html()))
        .replace("SHELL", _loading_code())
        .replace("BODY", body)
    )
    (tmp_path / "driver.mjs").write_text(driver)
    proc = subprocess.run(
        [NODE, "driver.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _assert_loading(snap: dict) -> None:
    assert snap["hidden"] is False, snap
    assert snap["text"] == "Loading...", snap
    assert snap["spanText"] == "Loading...", "the text goes in the span of the line"


def _assert_done(snap: dict) -> None:
    assert snap["hidden"] is True, snap
    assert snap["text"] == "", snap
    assert snap["spanText"] == "", "the span stays in the line, emptied"


# ------------------------------------------------------------------ the markup


def test_the_loading_line_is_a_hidden_thinking_element_with_one_span():
    lines = [e for e in _elements(_html()) if e["attrs"].get("id") == "view-loading"]
    assert len(lines) == 1
    line = lines[0]
    classes = line["attrs"].get("class", "").split()
    assert "sl-thinking" in classes
    assert "hint" not in classes
    assert "hidden" in line["attrs"]
    # nothing but the span, no whitespace either: the line's text is empty when nothing loads
    assert [c["tag"] if isinstance(c, dict) else c for c in line["children"]] == ["span"]
    assert line["children"][0]["children"] == []


# ------------------------------------------------------------------ viewLoading()


@needs_node
@pytest.mark.parametrize("end", ["drawTab", "failTab"])
def test_with_no_motion_module_the_line_shows_while_a_tab_waits(tmp_path, end):
    out = _run(
        tmp_path,
        f"""
        out.before = snap();
        await startTab("debug");
        out.during = snap();
        await {end}();
        out.after = snap();
        """,
    )
    assert out["before"]["hidden"] is True
    _assert_loading(out["during"])
    _assert_done(out["after"])


@needs_node
def test_the_line_and_the_view_are_busy_only_while_a_tab_loads(tmp_path):
    out = _run(
        tmp_path,
        """
        out.before = snap();
        await startTab("debug");
        out.first = snap();
        await startTab("catalogue"); // a second tab before the first answered
        out.second = snap();
        await drawTab();
        out.after = snap();
        """,
    )
    for name in ("first", "second"):
        assert out[name]["busy"] == "true", name
        assert out[name]["viewBusy"] == "true", name
    for name in ("before", "after"):
        assert out[name]["busy"] is None, name
        assert out[name]["viewBusy"] is None, name


@needs_node
def test_showing_and_clearing_the_text_keeps_the_other_children(tmp_path):
    out = _run(
        tmp_path,
        """
        const other = doc.createElement("span");
        other.className = "sl-thinking__matrix";
        line.prepend(other); // where the kit puts its matrix
        const kept = () => other.parentNode === line && !!span && span.parentNode === line;
        await startTab("debug");
        out.during = { ...snap(), kept: kept() };
        await drawTab();
        out.after = { ...snap(), kept: kept() };
        """,
    )
    assert out["during"]["kept"], "showing the text deleted a child of the line"
    assert out["after"]["kept"], "clearing the text deleted a child of the line"
    _assert_loading(out["during"])
    _assert_done(out["after"])


# ------------------------------------------------------------------ fx.js mounts the matrix


@needs_node
def test_mount_thinking_is_called_once_on_the_loading_line(tmp_path):
    out = _run(
        tmp_path,
        """
        await startTab("debug");
        await drawTab();
        await idle();
        const calls = () => globalThis.thinking || [];
        out.loaded = calls().length;
        out.onLine = calls()[0] === line;
        for (const name of ["catalogue", "routes"]) {
          await startTab(name);
          await drawTab();
        }
        out.afterTabs = calls().length;
        """,
        motion=MOTION_STUB,
    )
    assert out["loaded"] == 1
    assert out["onLine"], "mountThinking must get #view-loading"
    assert out["afterTabs"] == 1


@needs_node
def test_a_line_busy_when_the_kit_loads_shows_the_matrix_until_loading_ends(tmp_path):
    out = _run(
        tmp_path,
        """
        await startTab("debug");
        await idle();
        out.during = snap();
        await drawTab();
        out.after = snap();
        await startTab("catalogue");
        out.again = snap();
        await failTab();
        out.end = snap();
        """,
        motion=REAL_KIT,
    )
    for name in ("during", "again"):
        _assert_loading(out[name])
        assert out[name]["matrices"] == 1, name
        assert out[name]["cells"] == 24, name
    for name in ("after", "end"):
        _assert_done(out[name])
        assert out[name]["matrices"] == 0, name


@needs_node
def test_a_line_not_busy_when_the_kit_loads_stays_hidden(tmp_path):
    out = _run(
        tmp_path,
        """
        await idle();
        out.idle = snap();
        await startTab("debug");
        out.during = snap();
        await drawTab();
        out.after = snap();
        """,
        motion=REAL_KIT,
    )
    assert out["idle"]["hidden"] is True
    assert out["idle"]["matrices"] == 0
    _assert_loading(out["during"])
    assert out["during"]["matrices"] == 1
    _assert_done(out["after"])
    assert out["after"]["matrices"] == 0


# ------------------------------------------------------------------ failures


@needs_node
@pytest.mark.parametrize("motion", [None, MOTION_THROWS], ids=["import-fails", "mount-throws"])
def test_a_motion_failure_keeps_the_effects_and_the_loading_line(tmp_path, motion):
    out = _run(
        tmp_path,
        """
        await idle();
        out.mounted = !!globalThis.mounted;
        out.hasMotion = window.roboemotMotion !== null;
        out.calls = (globalThis.thinking || []).length;
        await startTab("debug");
        out.during = snap();
        await drawTab();
        out.after = snap();
        """,
        motion=motion,
    )
    assert out["mounted"], "the effects must still mount"
    assert out["hasMotion"] is (motion is not None), "a loaded motion module stays set"
    assert out["calls"] == (0 if motion is None else 1)
    _assert_loading(out["during"])
    _assert_done(out["after"])
