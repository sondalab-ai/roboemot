"""CDR-0008: dialogs, toasts, folds and the theme switch use the kit's dither dissolve (SPEC 12).

The tests run the served page scripts (theme.js, settings.js, live.js, emotions.js, tools.js,
app.js) in plain Node on a small DOM built from index.html (no npm packages), with a stub motion
module as `window.roboemotMotion`. The stub keeps every "out" dissolve pending until the test
releases it, and the page's timers run only when the test fires them: nothing depends on the clock.
"""

# ruff: noqa: E501 (the embedded page and DOM scripts are JavaScript, not wrapped as Python)

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from roboemot.webui import server as server_module
from test_webui_thinking_cdr0007 import _html

STATIC = server_module.STATIC_DIR

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")

# As much of the DOM as the page scripts use. An unknown selector throws.
DOM = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const observers = [];
let navigations = 0; // form submits the page did not prevent: a browser would reload

class Event {
  constructor(type, init = {}) {
    this.type = type;
    this.bubbles = !!init.bubbles;
    this.cancelable = !!init.cancelable;
    this.key = init.key;
    this.defaultPrevented = false;
    this.stopped = false;
    this.target = null;
    this.currentTarget = null;
  }
  preventDefault() { if (this.cancelable) this.defaultPrevented = true; }
  stopPropagation() { this.stopped = true; }
}

class Target {
  constructor() { this.listeners = new Map(); }
  addEventListener(type, fn, options) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push({ fn, once: !!(options && options.once) });
  }
  removeEventListener(type, fn) {
    this.listeners.set(type, (this.listeners.get(type) || []).filter((l) => l.fn !== fn));
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    for (let node = this; node; node = ev.bubbles ? node.parentNode : null) {
      ev.currentTarget = node;
      for (const l of [...(node.listeners.get(ev.type) || [])]) {
        if (l.once) node.removeEventListener(ev.type, l.fn);
        l.fn.call(node, ev);
      }
      if (typeof node["on" + ev.type] === "function") node["on" + ev.type](ev);
      if (ev.stopped) break;
    }
    return !ev.defaultPrevented;
  }
}

const changed = (parent) => {
  for (const o of observers) {
    if (!o.options || !o.options.childList) continue;
    if (o.target !== parent && !(o.options.subtree && o.target.contains(parent))) continue;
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

class Node extends Target {
  constructor() { super(); this.parentNode = null; }
  get isConnected() {
    for (let n = this; n; n = n.parentNode) if (n === doc.documentElement) return true;
    return false;
  }
  remove() {
    const p = this.parentNode;
    if (!p) return;
    p.childNodes.splice(p.childNodes.indexOf(this), 1);
    this.parentNode = null;
    changed(p);
  }
  replaceWith(node) {
    const p = this.parentNode;
    if (!p) return;
    p.insertBefore(node, this);
    this.remove();
  }
}
class Text extends Node {
  constructor(data) { super(); this.nodeType = 3; this.data = String(data); }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
}
const asNode = (n) => (n instanceof Node ? n : new Text(n));

class Element extends Node {
  constructor(tag) {
    super();
    this.nodeType = 1;
    this.localName = tag.toLowerCase();
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.childNodes = [];
    this.style = {
      setProperty(name, value) { this[name] = value; },
      getPropertyValue(name) { return this[name] || ""; },
    };
  }
  get ownerDocument() { return doc; }
  getAttribute(n) { return this.attrs.has(n) ? this.attrs.get(n) : null; }
  hasAttribute(n) { return this.attrs.has(n); }
  setAttribute(n, v) { this.attrs.set(n, String(v)); }
  removeAttribute(n) { this.attrs.delete(n); }
  toggleAttribute(n, force) {
    const on = force === undefined ? !this.attrs.has(n) : !!force;
    if (on && !this.attrs.has(n)) this.setAttribute(n, "");
    if (!on) this.removeAttribute(n);
    return on;
  }
  get id() { return this.getAttribute("id") || ""; }
  set id(v) { this.setAttribute("id", v); }
  get className() { return this.getAttribute("class") || ""; }
  set className(v) { this.setAttribute("class", v); }
  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(v) { this.toggleAttribute("hidden", !!v); }
  get disabled() { return this.hasAttribute("disabled"); }
  set disabled(v) { this.toggleAttribute("disabled", !!v); }
  get open() { return this.hasAttribute("open"); }
  set open(v) { this.toggleAttribute("open", !!v); }
  get tabIndex() { return Number(this.getAttribute("tabindex") || 0); }
  set tabIndex(v) { this.setAttribute("tabindex", v); }
  get type() {
    return this.getAttribute("type") || (this.localName === "button" ? "submit" : this.localName === "input" ? "text" : "");
  }
  get checked() { return this._checked === undefined ? this.hasAttribute("checked") : this._checked; }
  set checked(v) { this._checked = !!v; }
  get options() { return this.querySelectorAll("option"); }
  get value() {
    if (this.localName === "select") {
      const options = this.options;
      if (this._chosen === null) return "";
      const hit = options.includes(this._chosen) ? this._chosen
        : options.filter((o) => o.hasAttribute("selected")).at(-1) || options[0];
      return hit ? hit.value : "";
    }
    if (this._value !== undefined) return this._value;
    if (this.localName === "textarea") return this.textContent;
    if (this.localName === "option") return this.getAttribute("value") ?? this.textContent;
    return this.getAttribute("value") ?? "";
  }
  set value(v) {
    if (this.localName === "select") this._chosen = this.options.find((o) => o.value === String(v)) || null;
    else this._value = String(v);
  }
  get dataset() {
    const attr = (k) => "data-" + String(k).replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());
    return new Proxy({}, {
      get: (_, k) => (this.hasAttribute(attr(k)) ? this.getAttribute(attr(k)) : undefined),
      set: (_, k, v) => { this.setAttribute(attr(k), v); return true; },
    });
  }
  get classList() {
    const list = () => this.className.split(/\s+/).filter(Boolean);
    const contains = (c) => list().includes(c);
    const add = (...cs) => { for (const c of cs) if (!contains(c)) this.className = [...list(), c].join(" "); };
    const remove = (...cs) => { this.className = list().filter((x) => !cs.includes(x)).join(" "); };
    const toggle = (c, force) => {
      const on = force === undefined ? !contains(c) : !!force;
      (on ? add : remove)(c);
      return on;
    };
    return { contains, add, remove, toggle };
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
    for (const c of [...this.childNodes]) c.remove();
    if (String(v) !== "") this.append(String(v));
  }
  insertBefore(node, ref) {
    node.remove();
    const at = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    this.childNodes.splice(at, 0, node);
    node.parentNode = this;
    changed(this);
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  append(...nodes) { for (const n of nodes) this.appendChild(asNode(n)); }
  prepend(...nodes) {
    const ref = this.firstChild;
    for (const n of nodes) this.insertBefore(asNode(n), ref);
  }
  replaceChildren(...nodes) {
    for (const c of [...this.childNodes]) c.remove();
    this.append(...nodes);
  }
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
  getBoundingClientRect() { return { top: 0, left: 0, width: 0, height: 0 }; }
  focus() { if (this.isConnected && !this.disabled) doc.focused = this; }
  blur() { if (doc.focused === this) doc.focused = null; }
  click() {
    if (this.disabled) return;
    const ev = new Event("click", { bubbles: true, cancelable: true });
    this.dispatchEvent(ev);
    if (ev.defaultPrevented || this.localName !== "button" || this.type !== "submit") return;
    const form = this.closest("form");
    if (!form) return;
    const submit = new Event("submit", { bubbles: true, cancelable: true });
    form.dispatchEvent(submit);
    if (!submit.defaultPrevented) navigations += 1;
  }
  showModal() {
    assert.ok(this.isConnected, "showModal() on a dialog that is not in the page");
    this.setAttribute("open", "");
  }
  close() {
    if (!this.hasAttribute("open")) return;
    this.removeAttribute("open");
    this.dispatchEvent(new Event("close"));
  }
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
  const part = /^(?:(\*)|([a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]|:not\(([^()]*)\)|:(scope|focus-within|focus|hover|first-child|last-child))/;
  let rest = compound;
  while (rest) {
    const m = part.exec(rest);
    if (!m) throw new Error("unsupported selector: " + compound);
    const [all, star, tag, id, cls, attr, value, not, pseudo] = m;
    rest = rest.slice(all.length);
    const peers = el.parentNode ? el.parentNode.children : [el];
    const ok = star ? true
      : tag ? el.localName === tag.toLowerCase()
      : id ? el.id === id
      : cls ? el.classList.contains(cls)
      : attr ? el.hasAttribute(attr) && (value === undefined || el.getAttribute(attr) === value)
      : not !== undefined ? !el.matches(not, scope)
      : pseudo === "scope" ? el === scope
      : pseudo === "focus-within" ? el.contains(doc.focused)
      : pseudo === "focus" ? el === doc.focused
      : pseudo === "hover" ? false
      : pseudo === "first-child" ? peers[0] === el
      : peers.at(-1) === el;
    if (!ok) return false;
  }
  return true;
}

const doc = new (class extends Target {
  constructor() {
    super();
    this.title = "";
    this.visibilityState = "visible";
    this.focused = null;
    this.implementation = { createHTMLDocument: () => ({ importNode: (node) => node }) };
  }
  createElement(tag) { return new Element(tag); }
  createElementNS(ns, tag) { return new Element(tag); }
  createTextNode(data) { return new Text(data); }
  get body() { return this.documentElement.querySelector("body"); }
  get activeElement() { return this.focused && this.focused.isConnected ? this.focused : this.body; }
  getElementById(id) { return this.documentElement.querySelector("#" + id); }
  querySelector(s) { return this.documentElement.querySelector(s); }
  querySelectorAll(s) { return this.documentElement.querySelectorAll(s); }
})();
const build = (d) => {
  const node = new Element(d.tag);
  for (const [k, v] of Object.entries(d.attrs)) node.setAttribute(k, v);
  for (const c of d.children) {
    if (typeof c === "string") node.appendChild(new Text(c));
    else if (c.tag !== "script") node.appendChild(build(c));
  }
  return node;
};
doc.documentElement = build(TREE);
"""

# The page, its API, its timers and the stub motion module.
PAGE = r"""
const row = (path, kind, value, extra = {}) => ({
  path, kind, value, default: value, writable: true, admin_only: false, private: false, advanced: false,
  secret: false, source: "default", description: "", nullable: false, ...extra,
});
const FIELDS = [
  row("voice.volume", "number", 1),
  row("voice.depth", "int", 2, { advanced: true }),
  row("tools.scheduler.max_items", "int", 20, { advanced: true }),
  row("tools.radio.stations", "keyed_list", ["Jazz"], { key: "name", writable: false, removable: [] }),
  row("tools.radio.stations.Jazz.name", "text", "Jazz"),
  row("tools.radio.stations.Jazz.url", "text", "stream"),
];
const error = (status, code) => ({ status, body: { error: code } });
const API = {
  "GET /api/strings": { body: { language: "en", strings: {} } },
  "GET /api/session": { body: { authenticated: true, csrf: "tok", pin_set: true } },
  "GET /api/enrollment/status": { body: { state: "idle", frames_collected: 0, frames_needed: 0, hints: [] } },
  "GET /api/live/viewers": { body: { video_viewers_active: false, poll_ms: 60000 } },
  "GET /api/live/state": error(404, "live_disabled"),
  "GET /api/live/audio": error(404, "live_disabled"),
  "GET /api/live/prompts": { body: { prompts: { enabled: false } } },
  "GET /api/settings": { body: { fields: FIELDS, robot: null } },
  "GET /api/tools/state": error(503, "tools_unavailable"),
  "GET /api/tools/skill_packs": { body: { packs: [], tools_listed: true, active: null } },
  "GET /api/tools/radio/catalogue": { body: { groups: [{ id: "jazz", stations: [
    { name: "Blue", url: "stream", genres: ["jazz"], language: "en", operator: "Op", bitrate_kbps: 128, official: true, policy_url: "", added: false },
  ] }] } },
  "GET /api/routes": { body: { name_max_chars: 64, presets: [], voices: {}, connect_timeout_s: {}, routes: [
    { name: "main", model: "m", endpoint: "host", locality: "cloud", kind: "chat", key: "none", removable: true, running: false },
  ] } },
  "GET /api/secrets": { body: { secrets: [], max_name_chars: 64, max_value_chars: 512 } },
};
const requests = [];
const fetchStub = async (path, init = {}) => {
  const key = (init.method || "GET") + " " + path.split("?")[0];
  requests.push(key);
  const hit = API[key] || error(404, "not_found");
  const status = hit.status || 200;
  return { ok: status < 300, status, headers: { get: () => null }, json: async () => structuredClone(hit.body) };
};

// A delayed timer runs only when the test fires it.
const timers = new Map();
let timerId = 0;
const runTimer = (id) => {
  const timer = timers.get(id);
  if (!timer) return;
  timers.delete(id);
  timer.fn();
};
const setTimeoutStub = (fn, ms = 0) => {
  const id = ++timerId;
  timers.set(id, { fn, ms });
  if (!(ms > 0)) setImmediate(() => runTimer(id));
  return id;
};
const settle = async () => { for (let i = 0; i < 10; i++) await new Promise((resolve) => setImmediate(resolve)); };
const fire = async (ms) => {
  for (const [id, timer] of [...timers]) if (timer.ms === ms) runTimer(id);
  await settle();
};

// The stub motion module: records each call; an "out" stays pending until release().
const log = [];
const held = [];
const calls = (...names) => log.filter((c) => names.includes(c.fn));
const hold = (el, done) => new Promise((resolve) => held.push({ el, done, resolve }));
const release = async () => {
  for (const h of held.splice(0)) { h.done(); h.resolve(true); }
  await settle();
};
const cancelHeld = (el) => {
  for (const h of held.filter((x) => x.el === el)) { held.splice(held.indexOf(h), 1); h.resolve(false); }
};
const panelOf = (button) => {
  const panel = doc.getElementById(button.getAttribute("aria-controls"));
  assert.ok(panel, "the toggle's aria-controls panel is not in the page");
  return panel;
};
const seen = (el, recipe) => ({
  el, recipe, connected: el.isConnected, hidden: el.hidden, filled: el.childElementCount,
  parent: el.parentNode ? el.parentNode.id : null,
});
const motion = {
  openDialog(el) {
    log.push({ fn: "openDialog", el, wasOpen: el.open, connected: el.isConnected });
    el.showModal();
    return Promise.resolve(true);
  },
  closeDialog(el) {
    log.push({ fn: "closeDialog", el });
    return hold(el, () => el.close());
  },
  dissolveIn(el, recipe) { log.push({ fn: "dissolveIn", ...seen(el, recipe) }); return Promise.resolve(true); },
  dissolveOut(el, recipe) { log.push({ fn: "dissolveOut", ...seen(el, recipe) }); return hold(el, () => {}); },
  openToast(el) { log.push({ fn: "openToast", el }); return Promise.resolve(true); },
  closeToast(el) { log.push({ fn: "closeToast", el }); return Promise.resolve(true); },
  openDisclosure(button) {
    const panel = panelOf(button);
    log.push({ fn: "openDisclosure", el: button, filled: panel.childElementCount });
    cancelHeld(panel);
    button.setAttribute("aria-expanded", "true");
    panel.hidden = false;
    return Promise.resolve(true);
  },
  closeDisclosure(button) {
    const panel = panelOf(button);
    log.push({ fn: "closeDisclosure", el: button });
    button.setAttribute("aria-expanded", "false");
    return hold(panel, () => { panel.hidden = true; });
  },
  selectSegment(item) {
    log.push({ fn: "selectSegment", el: item, pressed: item.getAttribute("aria-pressed") });
    for (const other of item.parentNode.children) other.setAttribute("aria-pressed", String(other === item));
    return Promise.resolve(true);
  },
};

const store = new Map();
const sandbox = {
  document: doc, Node, Element, Event, MutationObserver, URL, console, queueMicrotask, performance,
  fetch: fetchStub,
  setTimeout: setTimeoutStub,
  clearTimeout: (id) => { timers.delete(id); },
  location: { hash: "", reload() {} },
  history: { replaceState() {} },
  localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) },
  navigator: { language: "en" },
  CSS: { escape: (s) => s },
  matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
  addEventListener() {},
  removeEventListener() {},
};
const page = vm.createContext(sandbox);
const run = (src) => vm.runInContext(src, page);
run("globalThis.window = globalThis;");
const setMotion = (value) => { page.roboemotMotion = value; };
setMotion(MOTION);
for (const name of ["theme.js", "settings.js", "live.js", "emotions.js", "tools.js", "app.js"]) {
  vm.runInContext(readFileSync(process.argv[2] + "/" + name, "utf8"), page, { filename: name });
}
await settle();

const $ = (selector) => {
  const node = doc.querySelector(selector);
  assert.ok(node, "not in the page: " + selector);
  return node;
};
const click = async (selector) => { $(selector).click(); await settle(); };
const openTab = (name) => click('#tabs [data-tab="' + name + '"]');

// One ask() with a PIN field; `result` stays "pending" until its promise resolves.
const askOne = (runCall = async () => {}) => {
  const d = { result: "pending", runs: 0 };
  run("ask")({ title: "T", pin: true, run: (args) => { d.runs += 1; return runCall(args); } })
    .then((value) => { d.result = value; });
  d.dialog = $("dialog");
  d.pin = $("#dialog-pin");
  d.cancel = d.dialog.querySelector('.sl-dialog__actions button[type="button"]');
  d.confirm = d.dialog.querySelector('.sl-dialog__actions button[type="submit"]');
  d.pin.value = "1234";
  return d;
};
// Enter in a field: a browser clicks the form's submit button unless the key is refused.
const pressEnter = async (input) => {
  const ev = new Event("keydown", { key: "Enter", bubbles: true, cancelable: true });
  input.dispatchEvent(ev);
  if (!ev.defaultPrevented) input.closest("form").querySelector('button[type="submit"]').click();
  await settle();
};
const escape = async (dialog) => {
  const ev = new Event("cancel", { cancelable: true });
  dialog.dispatchEvent(ev);
  await settle();
  return ev;
};
const toastOf = (region) => $("#" + region + " .sl-toast");
const dissolved = (fn, el, recipe) => calls(fn).filter((c) => c.el === el && c.recipe === recipe).length;
const folds = () => calls("dissolveIn").filter((c) => c.recipe === "disclosure");

// The five toggles that go through openDisclosure / closeDisclosure.
const TOGGLES = {
  nested: async () => {
    await openTab("settings");
    await click("#grp-core-tools");
    return '[data-entry="tools.radio.stations.Jazz"] .sl-disclosure';
  },
  "tools-advanced": async () => {
    await openTab("tools");
    return '[data-tools-card="scheduler"] .sl-disclosure';
  },
  "tools-catalogue": async () => {
    await openTab("tools");
    return "#tools-catalogue-toggle";
  },
  "live-prompts": async () => {
    await openTab("live");
    return "#live-prompts-toggle";
  },
  "route-edit": async () => {
    await openTab("routes");
    return 'button[aria-controls="route-main-edit"]';
  },
};
"""


def _run(tmp_path: Path, body: str, *, motion: str = "motion") -> None:
    """Runs `body` in the page; `motion` is the value of window.roboemotMotion at load."""
    driver = (
        DOM.replace("TREE", json.dumps(_html()))
        + PAGE.replace("setMotion(MOTION);", f"setMotion({motion});")
        + body
        + "\nprocess.exit(0);\n"
    )
    (tmp_path / "driver.mjs").write_text(driver)
    proc = subprocess.run(
        [NODE, "driver.mjs", str(STATIC)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]


# ------------------------------------------------------------------ ask()


@pytest.mark.parametrize(("action", "result"), [("confirm", "true"), ("cancel", "null")])
def test_ask_opens_through_the_kit_and_resolves_after_the_close_dissolve(tmp_path, action, result):
    _run(
        tmp_path,
        f"""
        const d = askOne();
        await settle();
        assert.equal(calls("openDialog").length, 1, "ask() must open through openDialog");
        const opened = calls("openDialog")[0];
        assert.ok(opened.el === d.dialog && opened.connected, "openDialog gets the dialog in the page");
        assert.equal(opened.wasOpen, false, "openDialog opens the dialog, not the page before it");

        d.{action}.click();
        await settle();
        assert.equal(calls("closeDialog").length, 1);
        assert.ok(calls("closeDialog")[0].el === d.dialog);
        assert.equal(d.result, "pending", "no result while the dialog dissolves out");
        assert.ok(d.dialog.open && d.dialog.isConnected, "the dialog stays while it dissolves out");

        await release();
        assert.equal(d.result, {result});
        assert.ok(!d.dialog.open && !d.dialog.isConnected);
        """,
    )


def test_a_closing_dialog_ignores_cancel_confirm_and_enter_after_a_submit(tmp_path):
    _run(
        tmp_path,
        """
        const d = askOne();
        d.confirm.click();
        await settle();
        assert.equal(calls("closeDialog").length, 1, "a successful submit closes through closeDialog");
        d.pin.value = "1234";
        d.cancel.click();
        await settle();
        d.confirm.click();
        await settle();
        await pressEnter(d.pin);
        assert.equal(d.runs, 1, "run is called once");
        assert.equal(calls("closeDialog").length, 1, "the dissolve is not started again");
        assert.equal(navigations, 0, "no unprevented form submit");
        assert.ok(d.dialog.open, "still dissolving");
        assert.equal(d.result, "pending");
        await release();
        assert.equal(d.result, true);
        assert.equal(d.runs, 1);
        """,
    )


def test_a_closing_dialog_ignores_cancel_confirm_and_enter_after_a_cancel(tmp_path):
    _run(
        tmp_path,
        """
        const d = askOne();
        d.cancel.click();
        await settle();
        assert.equal(calls("closeDialog").length, 1, "Cancel closes through closeDialog");
        d.cancel.click();
        await settle();
        d.confirm.click();
        await settle();
        await pressEnter(d.pin);
        assert.equal(d.runs, 0, "a cancelled dialog sends nothing");
        assert.equal(calls("closeDialog").length, 1);
        assert.equal(navigations, 0, "no unprevented form submit");
        await release();
        assert.equal(d.result, null);
        assert.equal(d.runs, 0);
        """,
    )


def test_the_cancel_event_is_always_refused_and_closes_only_when_idle(tmp_path):
    _run(
        tmp_path,
        """
        let answer;
        const busy = askOne(() => new Promise((resolve) => { answer = resolve; }));
        busy.confirm.click();
        await settle();
        let ev = await escape(busy.dialog);
        assert.ok(ev.defaultPrevented, "refused while a request is pending");
        assert.equal(calls("closeDialog").length, 0, "no close while a request is pending");
        assert.ok(busy.dialog.open);
        answer();
        await settle();
        await release();
        assert.equal(busy.result, true);

        log.length = 0;
        const idle = askOne();
        ev = await escape(idle.dialog);
        assert.ok(ev.defaultPrevented, "refused with no request too: the kit closes the dialog");
        assert.equal(calls("closeDialog").length, 1);
        assert.ok(calls("closeDialog")[0].el === idle.dialog);
        assert.ok(idle.dialog.open);
        await release();
        assert.equal(idle.result, null);
        assert.ok(!idle.dialog.isConnected);
        """,
    )


def test_an_expired_session_closes_the_dialog_without_a_dissolve(tmp_path):
    _run(
        tmp_path,
        """
        const d = askOne(async () => {
          throw Object.assign(new Error("unauthorized"), { status: 401 });
        });
        await settle();
        assert.equal(calls("openDialog").length, 1, "the dialog opens through the kit");
        d.confirm.click();
        await settle(); // nothing is released: a dissolve would still be pending
        assert.ok(!d.dialog.open && !d.dialog.isConnected, "closed at once");
        assert.equal(d.result, null);
        """,
    )


# ------------------------------------------------------------------ notice()


@pytest.mark.parametrize(
    ("is_error", "region"), [("false", "notice-polite"), ("true", "notice-alert")]
)
def test_a_toast_dissolves_in_and_leaves_after_its_dissolve_out(tmp_path, is_error, region):
    _run(
        tmp_path,
        f"""
        run("notice")("Hello", {is_error});
        await settle();
        const toast = toastOf("{region}");
        assert.equal(dissolved("dissolveIn", toast, "toast"), 1, "the new toast dissolves in");
        assert.equal(calls("dissolveIn")[0].parent, "{region}", "after it is in its live region");

        await click("#{region} .sl-toast__dismiss");
        assert.equal(dissolved("dissolveOut", toast, "toast"), 1, "dismiss dissolves it out");
        assert.ok(toast.isConnected, "it stays until the dissolve resolves");
        await release();
        assert.ok(!toast.isConnected);
        assert.equal(calls("openToast", "closeToast").length, 0);
        """,
    )


def test_a_timed_out_toast_leaves_after_its_dissolve_out(tmp_path):
    _run(
        tmp_path,
        """
        run("notice")("Saved");
        const toast = toastOf("notice-polite");
        await fire(run("NOTICE_SUCCESS_MS"));
        assert.equal(dissolved("dissolveOut", toast, "toast"), 1, "a timeout dissolves it out");
        assert.ok(toast.isConnected, "it stays until the dissolve resolves");
        await release();
        assert.ok(!toast.isConnected);
        """,
    )


@pytest.mark.parametrize("next_message", ["Second", ""], ids=["new-message", "clear"])
def test_a_new_message_or_a_clear_removes_the_old_toast_at_once(tmp_path, next_message):
    _run(
        tmp_path,
        f"""
        const notice = run("notice");
        const next = {json.dumps(next_message)};

        // a toast at rest: gone in the same task, with no dissolve out
        notice("First");
        let old = toastOf("notice-polite");
        assert.equal(dissolved("dissolveIn", old, "toast"), 1);
        notice(next);
        assert.ok(!old.isConnected, "removed at once");
        assert.equal(calls("dissolveOut").length, 0);

        // a toast already dissolving out: gone at once too
        notice("Third");
        old = toastOf("notice-polite");
        old.querySelector(".sl-toast__dismiss").click();
        await settle();
        assert.equal(dissolved("dissolveOut", old, "toast"), 1);
        assert.ok(old.isConnected);
        notice(next);
        assert.ok(!old.isConnected, "removed at once");
        const shown = doc.querySelectorAll("#notice .sl-toast");
        assert.equal(shown.length, next ? 1 : 0);
        await release();
        for (const toast of shown) assert.ok(toast.isConnected, "the stale dissolve leaves it");
        """,
    )


# ------------------------------------------------------------------ the folds

TOGGLE_NAMES = ["nested", "tools-advanced", "tools-catalogue", "live-prompts", "route-edit"]


@pytest.mark.parametrize("name", TOGGLE_NAMES)
def test_a_fold_click_opens_or_closes_through_the_kit(tmp_path, name):
    _run(
        tmp_path,
        f"""
        const selector = await TOGGLES[{json.dumps(name)}]();
        const toggle = $(selector);
        const panel = panelOf(toggle);
        assert.equal(toggle.getAttribute("aria-expanded"), "false");
        assert.ok(panel.hidden);
        assert.equal(log.filter((c) => c.fn.endsWith("Disclosure")).length, 0);
        const kit = () => log.filter((c) => c.fn.endsWith("Disclosure")).map((c) => c.fn);

        await click(selector);
        assert.deepEqual(kit(), ["openDisclosure"]);
        assert.ok(calls("openDisclosure")[0].el === toggle);
        assert.ok(calls("openDisclosure")[0].filled > 0, "the body is filled before the dissolve");
        assert.ok(!panel.hidden);

        await click(selector);
        assert.deepEqual(kit(), ["openDisclosure", "closeDisclosure"]);
        assert.ok(calls("closeDisclosure")[0].el === toggle);
        assert.ok(!panel.hidden, "the panel stays shown while it dissolves out");

        // aria-expanded is "false" while it closes: the next click opens again
        await click(selector);
        assert.deepEqual(kit(), ["openDisclosure", "closeDisclosure", "openDisclosure"]);
        await release();
        assert.ok(!panel.hidden);
        assert.equal(toggle.getAttribute("aria-expanded"), "true");

        await click(selector);
        await release();
        assert.ok(panel.hidden);
        assert.equal(toggle.getAttribute("aria-expanded"), "false");
        """,
    )


def test_the_live_prompts_are_still_asked_for_when_the_panel_opens(tmp_path):
    _run(
        tmp_path,
        """
        const selector = await TOGGLES["live-prompts"]();
        await click(selector);
        assert.equal(calls("openDisclosure").length, 1);
        assert.ok(requests.includes("GET /api/live/prompts"));
        """,
    )


def test_a_panel_restored_open_by_a_redraw_shows_with_no_dissolve(tmp_path):
    _run(
        tmp_path,
        """
        const nested = await TOGGLES.nested();
        await click("#grp-core-voice");
        await click("#adv-core-voice-toggle");
        await click(nested);
        assert.equal(calls("openDisclosure").length, 1);
        assert.equal(folds().length, 3, "two groups and one advanced fold opened by a click");

        log.length = 0;
        await openTab("settings");
        for (const id of ["grp-core-voice-body", "adv-core-voice", "grp-core-tools-body"]) {
          assert.ok(!$("#" + id).hidden, id);
        }
        assert.equal($(nested).getAttribute("aria-expanded"), "true");
        assert.ok(!panelOf($(nested)).hidden);
        assert.equal(log.length, 0, "a redraw plays nothing");

        await openTab("tools");
        await click("#tools-catalogue-toggle");
        assert.equal(calls("openDisclosure").length, 1);
        log.length = 0;
        await openTab("tools");
        assert.ok(!$("#tools-catalogue").hidden);
        assert.equal($("#tools-catalogue-toggle").getAttribute("aria-expanded"), "true");
        assert.equal(log.length, 0, "a redraw plays nothing");
        """,
    )


def test_only_a_click_that_opens_a_group_or_advanced_fold_dissolves_the_new_body(tmp_path):
    _run(
        tmp_path,
        """
        await openTab("settings");
        assert.equal(folds().length, 0);

        await click("#grp-core-voice");
        assert.equal(folds().length, 1, "opening a group dissolves its body in");
        let call = folds()[0];
        assert.ok(call.el === $("#grp-core-voice-body"));
        assert.ok(call.connected && !call.hidden && call.filled > 0, "after the redraw");

        await click("#adv-core-voice-toggle");
        assert.equal(folds().length, 2, "opening the advanced fold dissolves its body in");
        call = folds()[1];
        assert.ok(call.el === $("#adv-core-voice"), "the redrawn body, not the replaced one");
        assert.ok(call.connected && !call.hidden && call.filled > 0);

        await click("#adv-core-voice-toggle"); // close the fold
        assert.ok($("#adv-core-voice").hidden);
        await click("#grp-core-voice"); // close the group
        assert.ok($("#grp-core-voice-body").hidden);
        assert.equal(folds().length, 2, "closing plays nothing");

        const search = $("#settings-search");
        search.value = "voice";
        search.dispatchEvent(new Event("input", { bubbles: true }));
        await fire(run("SETTING_SEARCH_DEBOUNCE_MS"));
        assert.ok(!$("#grp-core-voice-body").hidden, "the search opens the group");
        assert.equal(folds().length, 2, "searching plays nothing");

        const only = $("#settings-changed");
        for (const on of [true, false]) {
          only.checked = on;
          only.dispatchEvent(new Event("change", { bubbles: true }));
          await settle();
        }
        assert.equal(folds().length, 2, "filtering plays nothing");
        """,
    )


# ------------------------------------------------------------------ the theme switch


def test_a_theme_click_sets_the_mode_then_selects_the_segment(tmp_path):
    _run(
        tmp_path,
        """
        const pressed = () => doc.querySelectorAll("#theme button")
          .filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.dataset.mode);
        assert.deepEqual(pressed(), ["auto"], "the first draw paints aria-pressed");
        assert.equal(calls("selectSegment").length, 0, "with no selectSegment");

        const theme = page.roboemotTheme;
        const set = theme.set;
        theme.set = (mode) => { log.push({ fn: "theme.set", mode }); set(mode); };
        log.length = 0;
        const dark = $('#theme button[data-mode="dark"]');
        dark.click();
        assert.deepEqual(log.map((c) => c.fn), ["theme.set", "selectSegment"]);
        assert.equal(log[0].mode, "dark");
        assert.ok(log[1].el === dark);
        assert.equal(log[1].pressed, "false", "selectSegment moves the state: no paint() before it");
        assert.deepEqual(pressed(), ["dark"]);
        """,
    )


# ------------------------------------------------------------------ with no motion module
# fx.js leaves window.roboemotMotion null until the kit loads: each control behaves as before,
# in the same task, and uses the kit from the first action after it has loaded.

NO_MOTION = ["null", "undefined"]


@pytest.mark.parametrize("absent", NO_MOTION)
def test_without_motion_the_dialog_opens_and_closes_in_the_same_task(tmp_path, absent):
    _run(
        tmp_path,
        """
        const first = askOne();
        assert.ok(first.dialog.open);
        const ev = new Event("cancel", { cancelable: true });
        first.dialog.dispatchEvent(ev);
        assert.equal(ev.defaultPrevented, false, "Esc closes the dialog natively");
        first.cancel.click();
        assert.ok(!first.dialog.open && !first.dialog.isConnected);
        await settle();
        assert.equal(first.result, null);

        const second = askOne();
        second.confirm.click();
        await settle();
        assert.equal(second.result, true);
        assert.equal(second.runs, 1);
        assert.ok(!second.dialog.isConnected);

        setMotion(motion); // the kit has loaded
        const third = askOne();
        assert.equal(calls("openDialog").length, 1, "the loaded kit is used");
        third.cancel.click();
        await release();
        assert.equal(third.result, null);
        """,
        motion=absent,
    )


@pytest.mark.parametrize("absent", NO_MOTION)
def test_without_motion_a_toast_leaves_in_the_same_task(tmp_path, absent):
    _run(
        tmp_path,
        """
        const notice = run("notice");
        notice("First");
        let toast = toastOf("notice-polite");
        toast.querySelector(".sl-toast__dismiss").click();
        assert.ok(!toast.isConnected);
        notice("Second");
        toast = toastOf("notice-polite");
        await fire(run("NOTICE_SUCCESS_MS"));
        assert.ok(!toast.isConnected);

        setMotion(motion); // the kit has loaded
        notice("Third");
        assert.equal(dissolved("dissolveIn", toastOf("notice-polite"), "toast"), 1);
        """,
        motion=absent,
    )


@pytest.mark.parametrize("absent", NO_MOTION)
@pytest.mark.parametrize("name", TOGGLE_NAMES)
def test_without_motion_a_fold_toggles_in_the_same_task(tmp_path, name, absent):
    _run(
        tmp_path,
        f"""
        const selector = await TOGGLES[{json.dumps(name)}]();
        const toggle = $(selector);
        const panel = panelOf(toggle);
        toggle.click();
        assert.equal(toggle.getAttribute("aria-expanded"), "true");
        assert.ok(!panel.hidden && panel.childElementCount > 0);
        toggle.click();
        assert.equal(toggle.getAttribute("aria-expanded"), "false");
        assert.ok(panel.hidden);
        await settle();

        setMotion(motion); // the kit has loaded
        await click(selector);
        assert.equal(calls("openDisclosure").length, 1, "the loaded kit is used");
        """,
        motion=absent,
    )


@pytest.mark.parametrize("absent", NO_MOTION)
def test_without_motion_a_settings_group_and_its_fold_toggle_as_before(tmp_path, absent):
    _run(
        tmp_path,
        """
        await openTab("settings");
        $("#grp-core-voice").click();
        assert.ok(!$("#grp-core-voice-body").hidden);
        $("#adv-core-voice-toggle").click();
        assert.ok(!$("#adv-core-voice").hidden && $("#adv-core-voice").childElementCount > 0);
        $("#adv-core-voice-toggle").click();
        assert.ok($("#adv-core-voice").hidden);
        $("#grp-core-voice").click();
        assert.ok($("#grp-core-voice-body").hidden);

        setMotion(motion); // the kit has loaded
        await click("#grp-core-voice");
        assert.equal(folds().length, 1, "the loaded kit is used");
        """,
        motion=absent,
    )


@pytest.mark.parametrize("absent", NO_MOTION)
def test_without_motion_a_theme_click_paints_in_the_same_task(tmp_path, absent):
    _run(
        tmp_path,
        """
        const state = (mode) => $('#theme button[data-mode="' + mode + '"]').getAttribute("aria-pressed");
        $('#theme button[data-mode="dark"]').click();
        assert.equal(state("dark"), "true");
        assert.equal(state("auto"), "false");

        setMotion(motion); // the kit has loaded
        $('#theme button[data-mode="light"]').click();
        assert.equal(calls("selectSegment").length, 1, "the loaded kit is used");
        """,
        motion=absent,
    )
