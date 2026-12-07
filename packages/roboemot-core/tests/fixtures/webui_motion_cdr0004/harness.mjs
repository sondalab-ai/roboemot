// Runs the page scripts, unmodified, on the stand-in DOM (dom.mjs), and stubs the motion module
// `window.roboemotMotion` that the page calls when it is loaded.
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { Document, DomNode, Ev, eventMethods } from "./dom.mjs";

const STATIC = new URL("../../../src/roboemot/webui/static/", import.meta.url);
const SCRIPTS = ["theme.js", "settings.js", "live.js", "emotions.js", "tools.js", "app.js"];

// The parts of index.html the scripts look up.
function skeleton(document) {
  const make = (parent, tag, attrs = {}) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    parent.append(node);
    return node;
  };
  const header = make(document.body, "header", { class: "sl-header" });
  make(header, "h1", { id: "title" });
  make(header, "div", { id: "theme", class: "sl-segmented", role: "group" });
  make(header, "button", { id: "logout", type: "button", hidden: "" });
  make(header, "div", { id: "tabs", role: "tablist", hidden: "" });
  const main = make(document.body, "main", {});
  const banner = make(main, "div", { id: "live-video-banner", hidden: "" });
  make(banner, "div", { class: "sl-callout__body" });
  make(main, "p", { id: "view-loading", hidden: "" });
  make(main, "div", { id: "view", role: "tabpanel" });
  const stack = make(document.body, "div", { id: "notice", class: "sl-toast-stack" });
  make(stack, "div", { id: "notice-polite", class: "sl-toast-stack__live", "aria-live": "polite" });
  make(stack, "div", { id: "notice-alert", class: "sl-toast-stack__live", role: "alert" });
}

function reply(status, body) {
  return { ok: status >= 200 && status < 300, status, headers: { get: () => null }, json: async () => body };
}

export const settle = async () => {
  for (let i = 0; i < 3; i++) await new Promise((resolve) => setTimeout(resolve, 0));
};
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Boots the page logged out. `routes` maps "GET /path" to a body; `before(window)` runs first. */
export async function loadPage({ routes = {}, before } = {}) {
  const document = new Document();
  skeleton(document);
  const store = new Map();
  const window = {
    document,
    console,
    URL,
    URLSearchParams,
    Node: DomNode,
    Event: Ev,
    CSS: { escape: (s) => s },
    navigator: { language: "en" },
    location: { hash: "", reload() {} },
    history: { replaceState() {} },
    localStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
    },
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    MutationObserver: class { observe() {} disconnect() {} },
    setTimeout: (fn, ms) => setTimeout(fn, ms),
    clearTimeout: (id) => clearTimeout(id),
    queueMicrotask,
  };
  window.window = window;
  eventMethods(window);
  const table = {
    "GET /api/strings": { language: "en", strings: {} },
    "GET /api/session": { authenticated: false, pin_set: true },
    ...routes,
  };
  window.fetch = async (path, init = {}) => {
    const hit = table[`${init.method} ${path.split("?")[0]}`];
    return hit === undefined ? reply(404, { error: "not_found" }) : reply(200, hit);
  };
  if (before) before(window);
  const context = vm.createContext(window);
  const run = (src, filename) => new vm.Script(src, { filename }).runInContext(context);
  for (const name of SCRIPTS) run(readFileSync(new URL(name, STATIC), "utf8"), name);
  await settle();
  return { window, document, run };
}

/**
 * A motion module that records every call. Like the kit's, `closeDialog` closes the dialog and
 * `closeDisclosure` hides the panel only when the out dissolve ends: here, on `finish()`.
 */
export function motionStub(window) {
  const calls = [];
  const pending = [];
  const log = (name, node, kind) => {
    const panelId = node.getAttribute("aria-controls");
    const panel = panelId ? window.document.getElementById(panelId) : null;
    calls.push({
      name, node, kind, panel,
      connected: node.isConnected, hidden: node.hidden, children: node.childNodes.length,
      parentId: node.parentNode ? node.parentNode.id : null,
      panelChildren: panel ? panel.childNodes.length : null,
    });
    return panel;
  };
  const later = (end) => new Promise((resolve) => pending.push(() => { end(); resolve(); }));
  const module = {
    openDialog(dialog) { log("openDialog", dialog); dialog.showModal(); return Promise.resolve(); },
    closeDialog(dialog) { log("closeDialog", dialog); return later(() => dialog.close()); },
    dissolveIn(node, kind) { log("dissolveIn", node, kind); return Promise.resolve(); },
    dissolveOut(node, kind) { log("dissolveOut", node, kind); return later(() => {}); },
    openDisclosure(toggle) {
      const panel = log("openDisclosure", toggle);
      toggle.setAttribute("aria-expanded", "true");
      if (panel) panel.hidden = false;
      return Promise.resolve();
    },
    closeDisclosure(toggle) {
      const panel = log("closeDisclosure", toggle);
      toggle.setAttribute("aria-expanded", "false");
      return later(() => { if (panel && toggle.getAttribute("aria-expanded") === "false") panel.hidden = true; });
    },
    selectSegment(button) {
      log("selectSegment", button);
      for (const other of button.parentNode.querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
    },
  };
  return {
    module,
    calls,
    of: (name) => calls.filter((c) => c.name === name),
    /** Ends every out dissolve started so far. */
    async finish() {
      for (const end of pending.splice(0)) end();
      await settle();
    },
  };
}

/** The page booted with the stub already loaded. */
export async function stubbedPage(options = {}) {
  let motion;
  const page = await loadPage({ ...options, before: (window) => { motion = motionStub(window); window.roboemotMotion = motion.module; } });
  return { ...page, motion };
}
