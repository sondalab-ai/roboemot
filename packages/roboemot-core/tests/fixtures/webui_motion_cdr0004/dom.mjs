// A small stand-in DOM for the web UI page scripts, with no dependency: the Python test suite runs
// where `npm ci` (jsdom) did not. It holds only what the scripts under test use. A selector it
// cannot read throws, so a gap shows as a failure and never as a silent miss.

export class Ev {
  constructor(type, init = {}) {
    this.type = type;
    this.bubbles = Boolean(init.bubbles);
    this.cancelable = Boolean(init.cancelable);
    this.key = init.key;
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this.stopped = false;
  }
  preventDefault() { if (this.cancelable) this.defaultPrevented = true; }
  stopPropagation() { this.stopped = true; }
}

/** Errors thrown by event listeners (a browser reports them and goes on). */
export const listenerErrors = [];

export function eventMethods(target) {
  const listeners = new Map();
  target.addEventListener = (type, fn, options) => {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push({ fn, once: Boolean(options && options.once) });
  };
  target.removeEventListener = (type, fn) => {
    listeners.set(type, (listeners.get(type) || []).filter((l) => l.fn !== fn));
  };
  target.fire = (ev) => {
    ev.currentTarget = target;
    const list = [...(listeners.get(ev.type) || [])];
    const handler = target["on" + ev.type];
    if (typeof handler === "function") list.push({ fn: handler, once: false });
    for (const l of list) {
      if (l.once) target.removeEventListener(ev.type, l.fn);
      try { l.fn.call(target, ev); } catch (err) { listenerErrors.push(err); }
    }
  };
}

export class DomNode {
  constructor(doc) {
    this.ownerDocument = doc;
    this.parentNode = null;
    this.childNodes = [];
    eventMethods(this);
  }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get children() { return this.childNodes.filter((n) => n instanceof Element); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get parentElement() { return this.parentNode instanceof Element ? this.parentNode : null; }
  hasChildNodes() { return this.childNodes.length > 0; }
  get isConnected() {
    for (let n = this; n; n = n.parentNode) if (n instanceof Document) return true;
    return false;
  }
  contains(other) {
    for (let n = other; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
  adopt(item) {
    const node = item instanceof DomNode ? item : new Text(this.ownerDocument, String(item));
    node.remove();
    node.parentNode = this;
    return node;
  }
  append(...items) { for (const item of items) this.childNodes.push(this.adopt(item)); }
  appendChild(node) { this.append(node); return node; }
  insertBefore(node, before) {
    if (!before) return this.appendChild(node);
    const child = this.adopt(node);
    this.childNodes.splice(this.childNodes.indexOf(before), 0, child);
    return child;
  }
  remove() {
    if (!this.parentNode) return;
    const siblings = this.parentNode.childNodes;
    siblings.splice(siblings.indexOf(this), 1);
    this.parentNode = null;
  }
  replaceChildren(...items) {
    for (const child of [...this.childNodes]) child.remove();
    this.append(...items);
  }
  replaceWith(node) {
    if (!this.parentNode) return;
    this.parentNode.insertBefore(node, this);
    this.remove();
  }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(value) {
    this.replaceChildren();
    if (value !== "" && value !== null && value !== undefined) this.append(String(value));
  }
  dispatchEvent(ev) {
    ev.target = this;
    for (let n = this; n && !ev.stopped; n = ev.bubbles ? n.parentNode : null) n.fire(ev);
    return !ev.defaultPrevented;
  }
  querySelectorAll(selector) {
    const wanted = parseSelector(selector);
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (wanted.some((chain) => matchChain(child, chain, chain.length - 1))) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
}

export class Text extends DomNode {
  constructor(doc, data) { super(doc); this.data = data; }
  get textContent() { return this.data; }
  set textContent(value) { this.data = String(value); }
}

// A selector list as chains of {combinator, tests}.
function parseSelector(selector) {
  return String(selector).split(",").map((part) => {
    const tokens = part.trim().match(/>|(?:\[[^\]]*\]|[^\s>[])+/g);
    const chain = [];
    let combinator = " ";
    for (const token of tokens) {
      if (token === ">") { combinator = ">"; continue; }
      chain.push({ combinator, tests: parseCompound(token) });
      combinator = " ";
    }
    return chain;
  });
}

function parseCompound(token) {
  const pattern = /^([a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]|:([\w-]+)/y;
  const tests = [];
  while (pattern.lastIndex < token.length) {
    const m = pattern.exec(token);
    if (!m) throw new Error("stand-in DOM: unsupported selector " + token);
    const [, tag, id, cls, attr, double, single, bare, pseudo] = m;
    if (tag) tests.push((e) => e.tagName === tag.toUpperCase());
    else if (id) tests.push((e) => e.getAttribute("id") === id);
    else if (cls) tests.push((e) => e.classList.contains(cls));
    else if (attr) {
      const value = double ?? single ?? bare;
      tests.push(value === undefined ? (e) => e.hasAttribute(attr) : (e) => e.getAttribute(attr) === value);
    } else if (pseudo === "focus-within") tests.push((e) => e.contains(e.ownerDocument.activeElement));
    else if (pseudo === "hover") tests.push(() => false);
    else throw new Error("stand-in DOM: unsupported pseudo-class " + pseudo);
  }
  return tests;
}

function matchChain(element, chain, at) {
  const { tests, combinator } = chain[at];
  if (!tests.every((test) => test(element))) return false;
  if (at === 0) return true;
  for (let up = element.parentElement; up; up = up.parentElement) {
    if (matchChain(up, chain, at - 1)) return true;
    if (combinator === ">") break;
  }
  return false;
}

export class Element extends DomNode {
  constructor(doc, tag) {
    super(doc);
    this.tagName = tag.toUpperCase();
    this.attributes = new Map();
    const styles = new Map();
    this.style = {
      setProperty: (name, value) => styles.set(name, String(value)),
      getPropertyValue: (name) => styles.get(name) || "",
    };
  }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.has(name) ? this.attributes.get(name) : null; }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  toggleAttribute(name, force) {
    const on = force === undefined ? !this.hasAttribute(name) : Boolean(force);
    if (on) this.setAttribute(name, ""); else this.removeAttribute(name);
    return on;
  }
  get id() { return this.getAttribute("id") || ""; }
  set id(value) { this.setAttribute("id", value); }
  get className() { return this.getAttribute("class") || ""; }
  set className(value) { this.setAttribute("class", value); }
  get classList() {
    const list = () => this.className.split(/\s+/).filter(Boolean);
    const save = (names) => { this.className = names.join(" "); };
    const add = (...names) => save([...new Set([...list(), ...names])]);
    const remove = (...names) => save(list().filter((n) => !names.includes(n)));
    const contains = (name) => list().includes(name);
    const toggle = (name, force) => {
      const on = force === undefined ? !contains(name) : Boolean(force);
      if (on) add(name); else remove(name);
      return on;
    };
    return { add, remove, contains, toggle };
  }
  get dataset() {
    const attr = (key) => "data-" + String(key).replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());
    return new Proxy({}, {
      get: (_, key) => (this.hasAttribute(attr(key)) ? this.getAttribute(attr(key)) : undefined),
      set: (_, key, value) => { this.setAttribute(attr(key), value); return true; },
    });
  }
  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(value) { this.toggleAttribute("hidden", Boolean(value)); }
  get disabled() { return this.hasAttribute("disabled"); }
  set disabled(value) { this.toggleAttribute("disabled", Boolean(value)); }
  get open() { return this.hasAttribute("open"); }
  get type() { return this.getAttribute("type") || (this.tagName === "BUTTON" ? "submit" : "text"); }
  get checked() { return this.isChecked ?? this.hasAttribute("checked"); }
  set checked(value) { this.isChecked = Boolean(value); }
  get options() { return this.querySelectorAll("option"); }
  get value() {
    if (this.tagName === "SELECT") {
      const options = this.options;
      const chosen = options.includes(this.chosen) ? this.chosen : options.find((o) => o.hasAttribute("selected")) || options[0];
      return chosen ? chosen.value : "";
    }
    if (this.typed !== undefined) return this.typed;
    if (this.hasAttribute("value")) return this.getAttribute("value");
    return this.tagName === "TEXTAREA" || this.tagName === "OPTION" ? this.textContent : "";
  }
  set value(value) {
    if (this.tagName === "SELECT") this.chosen = this.options.find((o) => o.value === String(value));
    else this.typed = String(value);
  }
  matches(selector) { return parseSelector(selector).some((chain) => matchChain(this, chain, chain.length - 1)); }
  closest(selector) {
    for (let n = this; n instanceof Element; n = n.parentNode) if (n.matches(selector)) return n;
    return null;
  }
  focus() { if (this.isConnected && !this.disabled) this.ownerDocument.focused = this; }
  blur() {
    if (this.ownerDocument.focused !== this) return;
    this.ownerDocument.focused = null;
    this.dispatchEvent(new Ev("blur"));
  }
  // As a browser: a disabled control ignores the click, and a submit button submits its form.
  click() {
    if (this.disabled) return;
    if (this.tagName === "INPUT" && this.type === "checkbox") {
      this.checked = !this.checked;
      this.dispatchEvent(new Ev("click", { bubbles: true }));
      this.dispatchEvent(new Ev("change", { bubbles: true }));
      return;
    }
    const go = this.dispatchEvent(new Ev("click", { bubbles: true, cancelable: true }));
    const form = this.tagName === "BUTTON" && this.type === "submit" ? this.closest("form") : null;
    if (go && form) form.dispatchEvent(new Ev("submit", { bubbles: true, cancelable: true }));
  }
  getBoundingClientRect() { return { height: 0, width: 0, top: 0, left: 0 }; }
  showModal() { this.setAttribute("open", ""); }
  close() {
    if (!this.hasAttribute("open")) return;
    this.removeAttribute("open");
    this.dispatchEvent(new Ev("close"));
  }
}

export class Document extends DomNode {
  constructor() {
    super(null);
    this.ownerDocument = this;
    this.focused = null;
    this.title = "";
    this.cookie = "";
    this.visibilityState = "visible";
    this.implementation = { createHTMLDocument: () => ({ importNode: (node) => node }) };
    this.documentElement = this.createElement("html");
    this.body = this.createElement("body");
    this.documentElement.append(this.body);
    this.append(this.documentElement);
  }
  get activeElement() { return this.focused && this.focused.isConnected ? this.focused : this.body; }
  createElement(tag) { return new Element(this, tag); }
  createElementNS(namespace, tag) { return new Element(this, tag); }
  createTextNode(data) { return new Text(this, String(data)); }
  getElementById(id) {
    const find = (node) => {
      for (const child of node.children) {
        if (child.getAttribute("id") === id) return child;
        const inner = find(child);
        if (inner) return inner;
      }
      return null;
    };
    return find(this);
  }
}
