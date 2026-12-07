// Runs the unmodified app.js on a minimal DOM (no jsdom, no packages) and plays one loading
// scenario. Usage: node page.cjs <app.js> <scenario>; stdin is the <html> tree of index.html as
// JSON. Prints what was observed as one JSON object; the assertions live in the pytest module.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");

const errors = [];
const failed = (err) => errors.push(String((err && err.stack) || err));
process.on("uncaughtException", failed);
process.on("unhandledRejection", failed);

// ---------------------------------------------------------------- DOM

const observers = [];

function notify(target, type) {
  for (const o of observers) {
    let node = target;
    while (node && node !== o.target) node = o.options.subtree ? node.parentNode : null;
    if (!node || !o.options[type]) continue;
    o.records.push({ type, target });
    if (o.records.length === 1) {
      queueMicrotask(() => {
        try { o.callback(o.records.splice(0)); } catch (err) { failed(err); }
      });
    }
  }
}

class MutationObserver {
  constructor(callback) { this.callback = callback; }
  observe(target, options) { observers.push({ callback: this.callback, target, options, records: [] }); }
  disconnect() {}
}

class Node {
  constructor() { this.parentNode = null; this.childNodes = []; this.listeners = {}; }
  get parentElement() { return this.parentNode; }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get children() { return this.childNodes.filter((c) => c instanceof Element); }
  get childElementCount() { return this.children.length; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get isConnected() {
    let node = this;
    while (node.parentNode) node = node.parentNode;
    return node.tagName === "HTML";
  }
  hasChildNodes() { return this.childNodes.length > 0; }
  contains(other) {
    for (let node = other; node; node = node.parentNode) if (node === this) return true;
    return false;
  }
  adopt(items, at) {
    const nodes = items.map((c) => (c instanceof Node ? c : new Text(String(c))));
    for (const node of nodes) node.remove();
    for (const node of nodes) node.parentNode = this;
    this.childNodes.splice(at === undefined ? this.childNodes.length : at, 0, ...nodes);
    if (nodes.length) notify(this, "childList");
  }
  append(...items) { this.adopt(items); }
  appendChild(node) { this.adopt([node]); return node; }
  prepend(...items) { this.adopt(items, 0); }
  insertBefore(node, ref) {
    this.adopt([node], ref ? this.childNodes.indexOf(ref) : undefined);
    return node;
  }
  removeChild(node) { node.remove(); return node; }
  remove() {
    const parent = this.parentNode;
    if (!parent) return;
    parent.childNodes.splice(parent.childNodes.indexOf(this), 1);
    this.parentNode = null;
    notify(parent, "childList");
  }
  replaceChildren(...items) {
    const had = this.childNodes.length;
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    if (items.length) this.adopt(items);
    else if (had) notify(this, "childList");
  }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(value) {
    const text = value === null || value === undefined ? "" : String(value);
    this.replaceChildren(...(text ? [text] : []));
  }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  removeEventListener() {}
}

class Text extends Node {
  constructor(data) { super(); this.data = data; }
  get textContent() { return this.data; }
  set textContent(value) { this.data = String(value); }
  get nodeValue() { return this.data; }
  set nodeValue(value) { this.data = String(value); }
}

// One compound selector: tag, #id, .class, [attr], [attr=value].
function matchesCompound(node, compound, scope) {
  const parts = compound.match(/:scope|\*|\[[^\]]*\]|[#.]?[\w-]+/g) || [];
  if (parts.join("") !== compound) throw new Error("selector not supported: " + compound);
  return parts.every((p) => {
    if (p === "*") return true;
    if (p === ":scope") return node === scope;
    if (p[0] === "#") return node.id === p.slice(1);
    if (p[0] === ".") return node.classList.contains(p.slice(1));
    if (p[0] !== "[") return node.tagName.toLowerCase() === p.toLowerCase();
    const [, name, value] = /^\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]$/.exec(p);
    return node.hasAttribute(name) && (value === undefined || node.getAttribute(name) === value);
  });
}

function matches(node, selector, scope) {
  return selector.split(",").some((one) => {
    const tokens = one.trim().replace(/\s*>\s*/g, " > ").match(/>|(?:\[[^\]]*\]|[^\s>[])+/g);
    const from = (el, i) => {
      if (!(el instanceof Element) || !matchesCompound(el, tokens[i], scope)) return false;
      if (i === 0) return true;
      if (tokens[i - 1] === ">") return from(el.parentNode, i - 2);
      for (let up = el.parentNode; up; up = up.parentNode) if (from(up, i - 1)) return true;
      return false;
    };
    return from(node, tokens.length - 1);
  });
}

class Element extends Node {
  constructor(tag) {
    super();
    this.tagName = tag.toUpperCase();
    this.attributes = new Map();
    this.log = []; // every attribute write: [name, value or null when removed]
    this.style = { setProperty() {} };
  }
  get nodeName() { return this.tagName; }
  getAttribute(name) { return this.attributes.has(name) ? this.attributes.get(name) : null; }
  hasAttribute(name) { return this.attributes.has(name); }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    this.log.push([name, String(value)]);
    notify(this, "attributes");
  }
  removeAttribute(name) {
    if (!this.attributes.delete(name)) return;
    this.log.push([name, null]);
    notify(this, "attributes");
  }
  toggleAttribute(name, force) {
    const on = force === undefined ? !this.hasAttribute(name) : Boolean(force);
    if (!on) this.removeAttribute(name);
    else if (!this.hasAttribute(name)) this.setAttribute(name, "");
    return on;
  }
  get id() { return this.getAttribute("id") || ""; }
  set id(value) { this.setAttribute("id", value); }
  get className() { return this.getAttribute("class") || ""; }
  set className(value) { this.setAttribute("class", value); }
  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(value) { this.toggleAttribute("hidden", Boolean(value)); }
  get ariaBusy() { return this.getAttribute("aria-busy"); }
  set ariaBusy(value) {
    if (value === null || value === undefined) this.removeAttribute("aria-busy");
    else this.setAttribute("aria-busy", value);
  }
  get classList() {
    const list = () => this.className.split(/\s+/).filter(Boolean);
    const write = (set) => { this.className = [...set].join(" "); };
    return {
      contains: (c) => list().includes(c),
      add: (...cs) => write(new Set([...list(), ...cs])),
      remove: (...cs) => write(list().filter((c) => !cs.includes(c))),
      toggle: (c, force) => {
        const set = new Set(list());
        const on = force === undefined ? !set.has(c) : Boolean(force);
        if (on) set.add(c);
        else set.delete(c);
        write(set);
        return on;
      },
    };
  }
  get dataset() {
    const out = {};
    for (const [k, v] of this.attributes) {
      if (k.startsWith("data-")) out[k.slice(5).replace(/-(\w)/g, (_, c) => c.toUpperCase())] = v;
    }
    return out;
  }
  matches(selector) { return !selector.includes(":focus") && matches(this, selector, this); }
  closest(selector) {
    for (let node = this; node; node = node.parentNode) if (matches(node, selector, this)) return node;
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (matches(c, selector, this)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  getBoundingClientRect() { return { height: 0, width: 0 }; }
  scrollIntoView() {}
  focus() {}
}

function build(tree) {
  if (typeof tree === "string") return new Text(tree);
  const node = new Element(tree.tag);
  for (const [k, v] of tree.attrs) node.attributes.set(k, v === null ? "" : v);
  for (const c of tree.children) {
    const child = build(c);
    child.parentNode = node;
    node.childNodes.push(child);
  }
  return node;
}

// ---------------------------------------------------------------- page

const root = build(JSON.parse(fs.readFileSync(0, "utf8")));
const body = root.querySelector("body");
const document = {
  documentElement: root,
  body,
  activeElement: body,
  title: "",
  visibilityState: "visible",
  createElement: (tag) => new Element(tag),
  createElementNS: (_, tag) => new Element(tag),
  createTextNode: (text) => new Text(String(text)),
  getElementById: (id) => root.querySelector("#" + id),
  querySelector: (s) => root.querySelector(s),
  querySelectorAll: (s) => root.querySelectorAll(s),
  addEventListener() {},
};

// `release()` answers GET /api/debug; every other request (the boot ones) stays open.
let release;
const answer = new Promise((resolve) => { release = resolve; });
const reply = (status, data) => ({
  ok: status < 300, status, headers: { get: () => null }, json: async () => data,
});

const page = {
  document, Node, MutationObserver, console, setTimeout, clearTimeout,
  navigator: { language: "en" },
  location: { hash: "" },
  history: { replaceState() {} },
  addEventListener() {},
  fetch: (path) => (path === "/api/debug" ? answer : new Promise(() => {})),
};
page.window = page;
vm.createContext(page);
const run = (src, filename) => new vm.Script(src, { filename }).runInContext(page);

// What app.js takes from the other page scripts and these scenarios do not need.
run([
  "settingsView", "liveView", "emotionsView", "toolsView", "liveStopAudio", "liveStopVideo",
  "liveStopPrompts", "pollForget", "liveBannerStart", "liveBannerStop", "resetSettingsState",
].map((name) => `function ${name}() {}`).join("\n"), "stubs.js");
run(fs.readFileSync(process.argv[2], "utf8"), "app.js");
run("state.strings = { loading: 'Loading...' };");

const line = document.getElementById("view-loading");
const view = document.getElementById("view");
const spans = () => line.children.filter((c) => c.tagName === "SPAN");
const snap = () => ({
  hidden: line.hidden,
  text: line.textContent,
  spans: spans().map((s) => s.textContent),
  lineBusy: line.getAttribute("aria-busy"),
  viewBusy: view.getAttribute("aria-busy"),
  drew: view.hasChildNodes(),
});
const open = (tab) => run(`showTab(${JSON.stringify(tab)})`);
const settle = async () => {
  for (let i = 0; i < 3; i++) await new Promise((resolve) => setTimeout(resolve, 0));
};

async function load(status) {
  open("debug");
  const during = snap();
  release(reply(status, status < 300 ? { sections: {} } : { error: "generic" }));
  await settle();
  return { during, after: snap() };
}

const scenarios = {
  draws: () => load(200),
  fails: () => load(500),

  async child() {
    const span = spans()[0] || null;
    const extra = new Element("div");
    line.prepend(extra);
    const seen = await load(200);
    const kept = () => extra.parentNode === line;
    return {
      ...seen,
      hadSpan: span !== null,
      extraKept: kept(),
      sameSpan: spans().length === 1 && spans()[0] === span,
    };
  },

  async immediate() {
    run(`TABS.live = async () => {
      newView();
      document.getElementById("view").append(el("p", {}, "x"));
      await new Promise(() => {});
    };
    TABS.catalogue = () => { newView(); return new Promise(() => {}); };`);
    line.log.length = 0;
    open("live");
    const during = snap();
    await settle();
    const after = snap();
    const log = line.log.slice();
    open("catalogue"); // the control: a tab that does wait
    return { during, after, log, waiting: snap() };
  },

  async overtaken() {
    run("TABS.catalogue = () => { newView(); return new Promise(() => {}); };");
    open("debug");
    open("catalogue");
    release(reply(200, { sections: {} }));
    await settle();
    return { after: snap() };
  },
};

(async () => {
  const seen = await scenarios[process.argv[3]]();
  await settle();
  seen.motion = typeof page.roboemotMotion;
  seen.errors = errors;
  process.stdout.write(JSON.stringify(seen), () => process.exit(0));
})().catch((err) => {
  process.stderr.write(String((err && err.stack) || err), () => process.exit(1));
});
