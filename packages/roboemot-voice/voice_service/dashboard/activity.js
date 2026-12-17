// The Activity view: a diagram of the service that lights up where each request is, and the steps as they happen.
// It reads /v1/activity, which only ever holds steps, tool names, tones and timings, never what anyone said.

const SVG = "http://www.w3.org/2000/svg";
const W = 176; // node width
const H = 64;  // node height

// Where each part sits in the 912 × 410 drawing.
const NODES = {
  in:      { x: 20,  y: 70,  title: "Your program", note: "sends speech or text" },
  listen:  { x: 252, y: 70,  title: "Hearing",      note: "" },
  think:   { x: 484, y: 70,  title: "Layer 1 · voice", note: "" },
  speak:   { x: 716, y: 70,  title: "Speaking",     note: "" },
  lookup:  { x: 484, y: 200, title: "Layer 2 · facts", note: "" },
  builtin: { x: 252, y: 330, title: "Built-in tools", note: "" },
  program: { x: 716, y: 330, title: "Your program's tools", note: "" },
};
const EDGES = [
  ["in", "listen"], ["listen", "think"], ["think", "speak"], ["in", "think", "over"],
  ["think", "lookup"], ["lookup", "builtin"], ["lookup", "program"], ["speak", "in", "back"],
];
const PULSE_MS = 900;
// A part stays lit at least this long after a step there, or quick ones (a built-in tool takes microseconds) never show.
const LIT_MS = 1500;
const LOG_ROWS = 80;
const KINDS = { converse: "Speech", listen: "Listening", reply: "Text", say: "Voice only", live: "Live", check: "Full check" };

const short = (name) => (name ?? "").split("/").at(-1).replace(/-enhanced$/, ""); // the full name is in the tooltip
const time = (at) => new Date(at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export class ActivityView {
  constructor({ call, lines, el, root }) {
    Object.assign(this, { call, lines, el, root });
    this.requests = new Map(); // short id → { kind, since, at: Set of nodes, last }
    this.lit = new Map();      // node → when it may go dark
    this.rows = [];
    this.watching = null;
    this.draw();
  }

  /** Watch while the view is open, stop when it closes. */
  toggle(open) {
    if (open && !this.watching) this.watch();
    if (!open && this.watching) { this.watching.abort(); this.watching = null; }
  }

  async watch() {
    const stop = new AbortController();
    this.watching = stop;
    this.state("info", "Connecting");
    try {
      const response = await this.call("/v1/activity", { raw: true, signal: stop.signal });
      this.requests.clear();
      this.rows = [];
      this.state("success", "Live");
      for await (const event of this.lines(response)) this.take(event);
      throw new Error("The service closed the connection.");
    } catch (error) {
      if (stop.signal.aborted) return;
      this.state("warning", error.status === 503 ? "Too many viewers" : "Reconnecting");
      await new Promise((resolve) => setTimeout(resolve, 3000));
      if (this.watching === stop) { this.watching = null; this.watch(); }
    }
  }

  state(tone, text) {
    const badge = this.root.querySelector("#activity-state");
    badge.className = `sl-badge sl-badge--${tone}${text === "Live" ? " sl-badge--live" : ""}`;
    badge.textContent = text;
  }

  // ── Events ────────────────────────────────────────────────────────────────

  take(event) {
    if (event.type === "map") return this.map(event);
    if (event.type === "programs") return this.programs(event);
    if (event.type !== "step") return;
    const live = !event.past;
    let r = this.requests.get(event.request);
    if (event.node === "request") {
      if (event.on) {
        this.requests.set(event.request, { kind: event.kind, since: event.at, at: new Set(), last: "in" });
      } else if (r) {
        this.requests.delete(event.request);
      }
      if (!event.on) this.log(event, event.status < 400 ? `Done in ${(event.seconds ?? 0).toFixed(1)} s` : `Ended with ${event.status}`,
        event.status >= 400 ? "danger" : "success");
      else this.log(event, "Arrived");
      this.paint();
      return;
    }
    if (!r) { // it began before this dashboard was watching
      r = { kind: event.kind, since: event.at, at: new Set(), last: "in" };
      this.requests.set(event.request, r);
    }
    const node = event.node === "tool" ? (event.by === "built-in" ? "builtin" : "program")
      : event.node === "filler" ? "speak" : event.node;
    if (event.on) {
      r.at.add(node);
      if (live) this.pulse(r.last, node);
      r.entered = performance.now();
      if (node !== "speak" || !r.at.has("think")) r.last = node;
    } else {
      r.at.delete(node);
      if (live) this.afterglow(node);
      if (live && node === "speak") this.pulse("speak", "in");
      if (node === "builtin" || node === "program") {
        // The answer goes back along the same line: after the way there has shown, even when the tool took no time.
        if (live) setTimeout(() => this.pulse(node, "lookup"), Math.max(0, PULSE_MS - (performance.now() - r.entered)));
        r.last = "lookup";
      }
    }
    if (event.on) this.log(event, this.describe(event));
    else if (event.node === "tool" && event.error) this.log(event, `${event.name} failed`, "danger");
    this.paint();
  }

  describe(event) {
    switch (event.node) {
      case "listen": return "Hearing what was said";
      case "think": return "Layer 1 writes the reply";
      case "lookup": return "Layer 2 looks up the facts";
      case "tool": return event.by === "built-in" ? `Built-in tool: ${event.name}` : `Your program's tool: ${event.name}`;
      case "speak": return event.emotion ? `Speaking, ${event.emotion}` : "Speaking";
      case "filler": return "A thinking sound fills the wait";
      default: return event.node;
    }
  }

  log(event, text, tone = null) {
    this.rows.unshift({ at: event.at, request: event.request, kind: event.kind, text, tone });
    this.rows.length = Math.min(this.rows.length, LOG_ROWS);
  }

  // ── Drawing ───────────────────────────────────────────────────────────────

  map(m) {
    const notes = {
      listen: short(m.listen),
      think: short(m.think),
      speak: m.speak,
      lookup: m.lookup ? short(m.lookup) : "same model as layer 1",
      builtin: m.built_in_groups.length ? m.built_in_groups.join(", ") : "none (BUILT_IN_TOOLS)",
    };
    const full = { listen: m.listen, think: m.think, lookup: m.lookup ?? notes.lookup, builtin: m.built_in.join(", ") || notes.builtin };
    for (const [key, note] of Object.entries(notes)) this.note(key, note, full[key]);
    this.programs(m);
  }

  programs(m) {
    const count = m.programs === 1 ? "1 program" : `${m.programs} programs`;
    this.note("program", m.program_tools.length ? `${count}: ${m.program_tools.slice(0, 4).join(", ")}${m.program_tools.length > 4 ? "…" : ""}`
      : m.programs ? `${count}, no tools` : "none registered");
  }

  /** The line under a part's name, cut to fit, with all of it (or `more`) in the tooltip. */
  note(key, text, more) {
    more ||= text;
    const node = this.svg.querySelector(`[data-node="${key}"] .act-node__note`);
    node.textContent = text.length > 24 ? `${text.slice(0, 23)}…` : text;
    node.parentNode.querySelector("title").textContent = `${NODES[key].title}: ${more}`;
  }

  draw() {
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", "0 0 912 410");
    svg.setAttribute("class", "act-map");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "The service's parts: your program, hearing, layer 1, speaking, layer 2, and the tools");
    const make = (tag, attrs, parent = svg) => {
      const node = document.createElementNS(SVG, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      parent.append(node);
      return node;
    };
    const defs = make("defs", {});
    const marker = make("marker", { id: "act-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    make("path", { d: "M0,0 L10,5 L0,10 z", class: "act-arrow" }, marker);

    this.edges = {};
    for (const [from, to, how] of EDGES) {
      const a = NODES[from], b = NODES[to];
      let d;
      // Text skips hearing, and the voice goes back to the program: two arcs over the top row.
      if (how === "over") d = `M${a.x + W / 2 + 24},${a.y} C${a.x + W / 2 + 24},${a.y - 34} ${b.x + W / 2},${b.y - 34} ${b.x + W / 2},${b.y}`;
      else if (how === "back") d = `M${a.x + W / 2 + 24},${a.y} C${a.x + W / 2 + 24},${a.y - 72} ${b.x + W / 2 - 24},${b.y - 72} ${b.x + W / 2 - 24},${b.y}`;
      else if (a.y === b.y) d = `M${a.x + W},${a.y + H / 2} L${b.x},${b.y + H / 2}`;
      else if (a.x === b.x) d = `M${a.x + W / 2},${a.y + H} L${b.x + W / 2},${b.y}`;
      else d = `M${a.x + W / 2},${a.y + H} C${a.x + W / 2},${b.y + H / 2} ${b.x + W / 2 + (b.x < a.x ? W / 2 : -W / 2)},${b.y + H / 2} ${b.x + (b.x < a.x ? W : 0)},${b.y + H / 2}`;
      const group = make("g", { class: "act-edge" });
      make("path", { d, class: "act-edge__line", "marker-end": "url(#act-arrow)" }, group);
      make("path", { d, class: "act-edge__flow" }, group);
      this.edges[`${from}>${to}`] = group;
    }
    const label = (x, y, text, anchor = "start") => make("text", { x, y, class: "act-label", "text-anchor": anchor }).append(text);
    label(456, 12, "the voice goes back, passage by passage", "middle");
    label(NODES.think.x + W / 2 - 64, NODES.think.y - 30, "text skips hearing", "end");
    label(NODES.lookup.x + W / 2 + 10, NODES.lookup.y - 30, "when it needs facts");

    this.nodes = {};
    for (const [key, n] of Object.entries(NODES)) {
      const group = make("g", { class: "act-node", "data-node": key, transform: `translate(${n.x},${n.y})` });
      make("title", {}, group).textContent = n.title;
      make("rect", { width: W, height: H, rx: 10, class: "act-node__box" }, group);
      make("text", { x: 14, y: 26, class: "act-node__title" }, group).textContent = n.title;
      make("text", { x: 14, y: 46, class: "act-node__note" }, group).textContent = n.note;
      const count = make("g", { class: "act-node__count", transform: `translate(${W - 16},16)` }, group);
      make("circle", { r: 10 }, count);
      make("text", { y: 4 }, count);
      this.nodes[key] = group;
    }
    this.svg = svg;
    this.root.querySelector("#activity-map").replaceChildren(svg);
  }

  pulse(from, to) {
    const edge = this.edges[`${from}>${to}`] ?? this.edges[`${to}>${from}`];
    if (!edge) return;
    edge.dataset.back = this.edges[`${from}>${to}`] ? "" : "yes";
    edge.classList.remove("act-edge--on");
    void edge.getBoundingClientRect(); // so the animation starts again
    edge.classList.add("act-edge--on");
    clearTimeout(edge.timer);
    edge.timer = setTimeout(() => edge.classList.remove("act-edge--on"), PULSE_MS);
  }

  afterglow(node) {
    this.lit.set(node, performance.now() + LIT_MS);
    clearTimeout(this.dark);
    this.dark = setTimeout(() => this.paint(), LIT_MS + 50);
  }

  paint() {
    const now = performance.now();
    for (const [node, until] of this.lit) if (until <= now) this.lit.delete(node);
    const counts = {};
    for (const r of this.requests.values()) for (const node of r.at) counts[node] = (counts[node] ?? 0) + 1;
    if (this.requests.size) counts.in = [...this.requests.values()].filter((r) => !r.at.size).length || undefined;
    for (const [key, group] of Object.entries(this.nodes)) {
      const n = counts[key] ?? 0;
      group.classList.toggle("act-node--on", n > 0 || this.lit.has(key));
      group.classList.toggle("act-node--done", n === 0); // lit a moment longer, without a count
      group.querySelector(".act-node__count text").textContent = String(n);
    }
    const { el } = this;
    const running = [...this.requests.entries()];
    this.root.querySelector("#activity-running").replaceChildren(...(running.length ? running.map(([id, r]) => el("li", {},
      el("span", { class: "mono" }, id), el("span", {}, KINDS[r.kind] ?? r.kind),
      el("span", { class: "act-where" }, [...r.at].map((k) => NODES[k].title).join(" + ") || "waiting for its turn")))
      : [el("li", { class: "act-empty" }, "Nothing right now. Try the Test section in another tab.")]));
    this.root.querySelector("#activity-log").replaceChildren(...(this.rows.length ? this.rows.map((row) => el("tr", {},
      el("td", { class: "mono" }, time(row.at)), el("td", { class: "mono" }, row.request), el("td", {}, KINDS[row.kind] ?? row.kind),
      el("td", {}, row.tone ? el("span", { class: `sl-badge sl-badge--${row.tone}` }, row.text) : row.text)))
      : [el("tr", {}, el("td", { colspan: 4 }, "No steps yet."))]));
  }
}
