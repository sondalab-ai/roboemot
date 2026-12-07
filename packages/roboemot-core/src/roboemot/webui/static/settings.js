"use strict";
// Settings page (SPEC 11A, 12): a mirror of the field catalogue served by /api/settings. Controls are
// generated from each descriptor's kind; groups render when opened. Shares the helpers of app.js
// (el, t, api, ask, notice, ...), so this file loads first and only calls them at run time.
// Text goes through textContent and styles through the CSSOM: the CSP forbids markup injection and style attributes.

const SETTING_CONTAINERS = ["dict_of_model", "keyed_list", "string_list_dict"];
const SETTING_ENTRY_KINDS = ["dict_of_model", "keyed_list"];
const SETTING_SLIDER_STEPS = 100;
const SETTING_DEFAULT_MAX_CHARS = 120;
const SETTING_ROUTE_URL = /^llm_routes\.[^.]+\.base_url$/;
const SETTING_ROUTE_VOICE = /^llm_routes\.([^.]+)\.voice$/;
const SETTING_SEARCH_DEBOUNCE_MS = 150;
const SETTING_SEARCH_MIN_CHARS = 2;
const SETTING_AUTO_OPEN_MAX = 50;
const SETTING_UNSAFE_KEYS = ["__proto__", "constructor", "prototype"];
const SETTING_LANGUAGE = "conversation.language"; // the page language (webui/api.py `_language`)
const SETTING_ADVANCED = "adv:"; // open/collapsed key prefix of a group's Advanced fold
// Purpose groups of the core sections, in page order (SPEC 11A); the nav heading of each is
// `settings_purpose_<id>`. A section no group lists goes last, under "Other", so a new schema
// section is never hidden.
const SETTING_PURPOSES = [
  { id: "safety", sections: ["safety"] },
  { id: "voice", sections: ["voice", "conversation"] },
  { id: "tools", sections: ["tools", "skill_packs"] },
  { id: "behaviour", sections: ["personality", "persona", "affect", "appraisal", "register", "expression", "circadian", "soothe"] },
  { id: "perception", sections: ["vision", "attention", "world", "surroundings", "identity", "enrollment", "music", "light", "catalogue"] },
  { id: "motion", sections: ["motion", "reflexes", "speech_motion", "dance", "expression_map", "gesture_map", "circadian_motion", "speech_motion_map", "dance_motion_map"] },
  { id: "models", sections: ["llm_routes", "llm_check", "privacy"] },
  { id: "system", sections: ["webui", "connectivity", "runtime", "data_dir", "schema_version"] },
];
const SETTING_OTHER_PURPOSE = "other";

const settingsState = {
  query: "", changedOnly: false, nullOnly: false, open: new Set(), collapsed: new Set(),
  groups: [], restartPending: false, restarting: false, serial: 0, data: null,
  leaves: new Map(), // built leaf rows by path, kept across reloads so unsaved edits elsewhere survive a save
  routes: null, // GET /api/routes for the voice rows (a promise), once per settings view
  voice: null, // GET /api/settings/voice: the voice-provider switch, read with the rows
  navHeads: [], // nav headings with their groups: a heading hides when all its items do
};
let revealedSettings = new Map(); // private fields shown after a PIN check, kept in memory only

// Drops everything the page learned: revealed private values, the catalogue and the view state.
// Called on logout before the API call, so nothing survives a failed logout request.
function resetSettingsState() {
  revealedSettings = new Map();
  Object.assign(settingsState, {
    query: "", changedOnly: false, nullOnly: false, open: new Set(), collapsed: new Set(), groups: [], restartPending: false, restarting: false, data: null, leaves: new Map(), routes: null, voice: null, navHeads: [],
  });
  clearTimeout(settingsState.timer);
  settingsState.timer = null;
  newView(); // a render or reload in flight must not draw or apply the catalogue after a logout
  const view = document.getElementById("view");
  if (view) view.replaceChildren();
}

// ---------------------------------------------------------------- model

// Rows of the catalogue with the revealed private fields merged in by path (a revealed container
// brings entry rows the plain list never had).
function mergeRevealed(fields) {
  const merged = new Map(fields.map((f) => [f.path, f]));
  for (const [path, shown] of revealedSettings) {
    const base = merged.get(path);
    merged.set(path, base ? { ...base, value: shown.value, default: shown.default, entry: shown.entry, removable: shown.removable } : shown);
  }
  return [...merged.values()];
}

// A `Literal[True]` field (the `*.additive` keys): one choice, fixed in code, so the page does not
// show it. It stays in the schema and the catalogue, because robot manifests set it.
const settingFixed = (row) => row.kind === "enum" && !row.nullable && Array.isArray(row.choices) &&
  row.choices.length === 1 && row.choices[0] === true;

// Nodes in a tree: a row sits under the nearest container that is a path prefix of it.
// Returns the top-level nodes in schema order. Fixed rows (`settingFixed`) are left out.
function settingsTree(fields) {
  const rows = mergeRevealed(fields).filter((row) => !settingFixed(row));
  const nodes = new Map(rows.map((row) => [row.path, { row, kids: [], parent: null }]));
  const top = [];
  for (const node of nodes.values()) {
    let parent = null;
    let path = node.row.path;
    while (!parent && path.includes(".")) {
      path = path.slice(0, path.lastIndexOf("."));
      const found = nodes.get(path);
      if (found && SETTING_CONTAINERS.includes(found.row.kind)) parent = found;
    }
    node.parent = parent;
    (parent ? parent.kids : top).push(node);
  }
  return top;
}

function settingsSections(top, scope, robot) {
  const order = [];
  const by = new Map();
  const plugin = scope === "robot" ? "robot." + robot.id + "." : null;
  for (const node of top) {
    const path = node.row.path;
    const name = plugin && path.startsWith(plugin) ? path.slice(plugin.length).split(".")[0] : path.split(".")[0];
    if (!by.has(name)) { by.set(name, []); order.push(name); }
    by.get(name).push(node);
  }
  const sections = order.map((name) => ({ id: scope + "-" + name, scope, title: name, nodes: by.get(name), purpose: null }));
  return scope === "core" ? byPurpose(sections) : sections;
}

// Core sections in purpose-group order (`SETTING_PURPOSES`), each with its `purpose` id. Sections
// no group lists follow in schema order under `SETTING_OTHER_PURPOSE`. Paths and ids do not change.
function byPurpose(sections) {
  const rank = (section) => {
    const at = SETTING_PURPOSES.findIndex((p) => p.sections.includes(section.title));
    return at < 0 ? [SETTING_PURPOSES.length, 0] : [at, SETTING_PURPOSES[at].sections.indexOf(section.title)];
  };
  return sections
    .map((section, n) => ({ section, n, rank: rank(section) }))
    .sort((a, b) => a.rank[0] - b.rank[0] || a.rank[1] - b.rank[1] || a.n - b.n)
    .map(({ section, rank: [at] }) => ({ ...section, purpose: at < SETTING_PURPOSES.length ? SETTING_PURPOSES[at].id : SETTING_OTHER_PURPOSE }));
}

const nodeText = (node) => (node.row.path + " " + (node.row.description || "")).toLowerCase();
const leafChanged = (row) => row.source === "runtime" || JSON.stringify(row.value) !== JSON.stringify(row.default);
const nodeRuntime = (node) => (SETTING_CONTAINERS.includes(node.row.kind) ? node.kids.some(nodeRuntime) : node.row.source === "runtime");

// Without a filter, the search words hit the node or one of its kids. With "changed only" or
// "only null" on, the words and every filter that is on must hold on the same leaf (a leaf's path
// holds its containers' paths); a container passes when one of its leaves does.
function nodeMatches(node, words, changedOnly, nullOnly) {
  const said = (n) => words.every((w) => nodeText(n).includes(w));
  const hit = (n) => said(n) || n.kids.some(hit);
  if (!changedOnly && !nullOnly) return hit(node);
  const kept = (n) => (SETTING_CONTAINERS.includes(n.row.kind)
    ? n.kids.some(kept)
    : said(n) && (!changedOnly || leafChanged(n.row)) && (!nullOnly || n.row.value === null));
  return kept(node);
}

// ---------------------------------------------------------------- small helpers

const nextSettingId = () => "set-" + settingsState.serial++;
const settingHidden = (row) => row.private && !revealedSettings.has(row.path);
const firstControl = (node) => node.querySelector("input, select, textarea");

function formatValue(value) {
  if (value === null || value === undefined) return "null";
  if (Array.isArray(value) && value.every((x) => typeof x === "string")) return value.join(", ") || "—";
  if (typeof value === "object" || Array.isArray(value)) return JSON.stringify(value);
  return value === "" ? "—" : String(value);
}

function clip(text) {
  return text.length > SETTING_DEFAULT_MAX_CHARS ? text.slice(0, SETTING_DEFAULT_MAX_CHARS) + "…" : text;
}

function setNested(target, path, value) {
  const parts = path.split(".");
  let at = target;
  for (const part of parts.slice(0, -1)) at = at[part] = at[part] || {};
  at[parts[parts.length - 1]] = value;
}

function fieldControl(inner) {
  return el("span", { class: FIELD_FX }, inner);
}

function paintSlider(slider) {
  const span = Number(slider.max) - Number(slider.min);
  const pct = span > 0 ? ((Number(slider.value) - Number(slider.min)) / span) * 100 : 0;
  slider.style.setProperty("--sl-slider-value", Math.min(100, Math.max(0, pct)) + "%");
}

// ---------------------------------------------------------------- controls
// Each builder returns {node, read(), labelFor?, ownsLabel?}. read() gives {value} or {code}, with the
// server's own error codes so the page maps them like a refusal. The server stays the authority.

function numberInput(desc, id, label) {
  const integer = desc.kind === "int";
  return el("input", {
    type: "number", id, class: "sl-field__input", step: integer ? "1" : "any",
    min: desc.ge, max: desc.le, value: desc.value === null || desc.value === undefined ? "" : String(desc.value),
    "aria-label": label,
  });
}

function readNumber(desc, input) {
  if (input.value.trim() === "") return { code: "value_type" };
  const n = Number(input.value);
  if (!Number.isFinite(n) || (desc.kind === "int" && !Number.isInteger(n))) return { code: "value_type" };
  if ((desc.gt !== null && desc.gt !== undefined && n <= desc.gt) ||
      (desc.ge !== null && desc.ge !== undefined && n < desc.ge) || (desc.le !== null && desc.le !== undefined && n > desc.le)) {
    return { code: "value_range" };
  }
  return { value: n };
}

const present = (v) => v !== null && v !== undefined;
const SETTING_MAX_FRACTION_DIGITS = 10; // a limit such as 0.001 is written as it is, not rounded to 0

// The limits of a numeric descriptor in words, in the page language, with its unit: "" when it has
// none. The lower limit is the stricter of `gt` (exclusive) and `ge` (inclusive); `le` is the upper.
function rangeText(desc) {
  const exclusive = present(desc.gt) && !(present(desc.ge) && desc.ge > desc.gt);
  const min = exclusive ? desc.gt : desc.ge;
  const max = desc.le;
  const key = present(min)
    ? (present(max) ? (exclusive ? "settings_range_above_max" : "settings_range_between") : (exclusive ? "settings_range_above" : "settings_range_min"))
    : (present(max) ? "settings_range_max" : null);
  if (!key) return "";
  const number = new Intl.NumberFormat(state.lang, { maximumFractionDigits: SETTING_MAX_FRACTION_DIGITS });
  const text = t(key, { min: present(min) ? number.format(min) : "", max: present(max) ? number.format(max) : "" });
  return desc.unit ? text + " " + t("settings_unit", { unit: desc.unit }) : text;
}

// The text of a range error for `desc`: with its limits when it has any, else the generic one.
function rangeError(desc) {
  const range = rangeText(desc);
  return range ? t("settings_range_error", { range }) : t("err_value_range");
}

function numberControl(desc, id, opts) {
  const input = numberInput(desc, id, opts.label);
  const parts = [fieldControl(input)];
  const bounded = desc.ge !== null && desc.ge !== undefined && desc.le !== null && desc.le !== undefined && desc.ge < desc.le;
  if (bounded && !opts.plain) {
    const step = desc.kind === "int" ? 1 : 10 ** Math.floor(Math.log10((desc.le - desc.ge) / SETTING_SLIDER_STEPS));
    const slider = el("input", {
      type: "range", class: "sl-slider", min: desc.ge, max: desc.le, step: String(step),
      value: input.value || String(desc.ge), "aria-label": t("settings_slider", { path: opts.label }),
    });
    paintSlider(slider);
    slider.addEventListener("input", () => { input.value = slider.value; paintSlider(slider); });
    input.addEventListener("input", () => {
      if (input.value.trim() === "") return;
      slider.value = input.value;
      paintSlider(slider);
    });
    parts.unshift(slider);
  }
  const range = opts.plain ? "" : rangeText(desc);
  // The unit beside the field is for the eye; the limits line states it for assistive technology,
  // and a field with a unit but no limits is described by the unit itself.
  const unitId = desc.unit && !opts.plain ? id + "-unit" : null;
  if (unitId) parts.push(el("span", { class: "hint", id: unitId }, desc.unit));
  const row = el("div", { class: "row" }, parts);
  const line = range ? el("p", { class: "hint setting-range", id: id + "-range" }, range) : null;
  const describedBy = line ? [line.id] : (unitId ? [unitId] : []);
  if (describedBy.length) input.setAttribute("aria-describedby", describedBy.join(" "));
  return {
    node: line ? el("div", { class: "stack" }, row, line) : row,
    labelFor: id, main: input, describedBy, read: () => readNumber(desc, input),
  };
}

function boolControl(desc, id, opts) {
  const input = el("input", { type: "checkbox", id, role: "switch", class: "sl-switch__input", checked: desc.value === true });
  const node = el("label", { class: "sl-switch" }, input, el("span", { class: "sl-switch__track" }),
    el("span", { class: "sl-switch__label" }, opts.label));
  return { node, main: input, ownsLabel: true, read: () => ({ value: input.checked }) };
}

const choiceText = (c) => (c === "" ? t("settings_choice_none") : String(c));
const blankValue = (v) => v === null || v === undefined || v === "";

// A select of `desc.choices`. A nullable field offers "(none)" for null. A blank value outside the
// choices shows "—" (nothing chosen yet); a saved value outside them stays shown, marked not valid,
// and reads as `value_choice` until another choice replaces it (SPEC 11A).
function enumControl(desc, id) {
  const choices = desc.choices || [];
  const known = choices.some((c) => c === desc.value);
  const empty = desc.nullable ? desc.value === null : !known && blankValue(desc.value);
  const stale = !known && !empty;
  const select = el("select", { id, class: "sl-field__input" },
    desc.nullable ? el("option", { value: "null", selected: desc.value === null }, t("settings_choice_none")) : [],
    !known && !desc.nullable && empty ? el("option", { value: "", selected: true }, "—") : [],
    stale ? el("option", { value: "", selected: true, "data-invalid": "1" }, t("settings_choice_invalid", { value: formatValue(desc.value) })) : [],
    choices.map((c, n) => el("option", { value: String(n), selected: c === desc.value }, choiceText(c))));
  const hint = stale ? el("p", { class: "sl-field__error", "data-stale": "1" }, t("settings_choice_invalid_hint")) : [];
  if (stale) select.setAttribute("aria-invalid", "true");
  const read = () => {
    if (select.value === "null") return { value: null };
    return select.value === "" ? { code: "value_choice" } : { value: choices[Number(select.value)] };
  };
  const field = el("span", { class: FIELD_FX }, el("span", { class: "sl-select" }, select));
  return { node: stale ? el("div", { class: "stack" }, field, hint) : field, labelFor: id, main: select, read };
}

// Prompt text (persona.prompt, persona.body_prompt) is prose: a textarea even when it is one line.
const PROMPT_PATH = /(^|[._])prompt$/;

function textControl(desc, id) {
  const multi = (typeof desc.value === "string" && desc.value.includes("\n")) || PROMPT_PATH.test(desc.path || "");
  const input = multi
    ? el("textarea", { id, class: "sl-field__input", rows: "3" }, desc.value)
    : el("input", { type: "text", id, class: "sl-field__input", value: desc.value === null || desc.value === undefined ? "" : String(desc.value) });
  return { node: fieldControl(input), labelFor: id, main: input, read: () => ({ value: input.value }) };
}

// A list of removable rows plus an Add button. `make(value, n)` builds one row's control.
function rowsControl(desc, id, opts, make, blank, initial, canRemove) {
  const list = el("div", { class: "stack" });
  const rows = [];
  const add = button(t("settings_add"), "plain", () => { addRow(blank(), true); firstControl(rows[rows.length - 1].box).focus(); },
    { small: true, attrs: { "aria-label": rowName(t("settings_add"), opts.label) } });
  const label = () => rows.forEach((r, n) => r.relabel(n + 1));
  const addRow = (value, fresh) => {
    const control = make(value, id + "-" + settingsState.serial++);
    const remove = button(t("settings_remove"), "plain", () => {
      rows.splice(rows.indexOf(entry), 1);
      box.remove();
      label();
    }, { small: true });
    remove.disabled = !(fresh || canRemove);
    const box = el("div", { class: "entry" }, control.node, remove);
    const entry = { control, box, relabel: (n) => remove.setAttribute("aria-label", rowName(t("settings_remove_n", { n }), opts.label)) };
    rows.push(entry);
    list.append(box);
    label();
  };
  initial.forEach((v) => addRow(v, false));
  return {
    node: el("div", { class: "stack", role: "group", "aria-label": opts.label }, list, el("div", { class: "row" }, add)),
    rows,
  };
}

function itemDesc(desc) {
  return { kind: desc.item_kind || "text", ge: null, le: null, unit: null, nullable: false, value: null, choices: null };
}

function tupleControl(desc, id, opts, value) {
  const item = itemDesc(desc);
  const cells = Array.from({ length: desc.length || 0 }, (_, n) => {
    const part = { ...item, value: value ? value[n] : null };
    const label = t("settings_tuple_item", { n: n + 1, total: desc.length });
    if (item.kind !== "text") return numberControl(part, id + "-" + n, { label, plain: true });
    const input = el("input", { type: "text", class: "sl-field__input", id: id + "-" + n, value: part.value === null ? "" : part.value, "aria-label": label });
    return { node: fieldControl(input), read: () => ({ value: input.value }) };
  });
  return {
    node: el("div", { class: "row", role: "group", "aria-label": opts.label }, cells.map((c) => c.node)),
    read: () => {
      const out = cells.map((c) => c.read());
      const bad = out.find((o) => o.code);
      return bad || { value: out.map((o) => o.value) };
    },
  };
}

function tupleListControl(desc, id, opts) {
  const blank = () => null;
  const made = rowsControl(desc, id, opts, (value, rid) => tupleControl(desc, rid, opts, value), blank, desc.value || [], true);
  return {
    node: made.node,
    read: () => {
      const out = made.rows.map((r) => r.control.read());
      return out.find((o) => o.code) || { value: out.map((o) => o.value) };
    },
  };
}

function chipsControl(desc, id, opts) {
  const items = [...(desc.value || [])];
  const chips = el("div", { class: "sl-chips", role: "group", "aria-label": opts.label });
  const paint = () => {
    const stale = (item) => desc.kind === "enum_list" && !(desc.choices || []).includes(item);
    chips.replaceChildren(...items.map((item) => {
      const shown = stale(item) ? t("settings_choice_invalid", { value: String(item) }) : String(item);
      return el("button", {
        type: "button", class: "sl-chip" + PRESS, ...(stale(item) ? { "data-invalid": "1" } : {}),
        "aria-label": rowName(shown, t("settings_remove")), // the item first, as shown (WCAG 2.5.3)
        onclick: () => { items.splice(items.indexOf(item), 1); paint(); },
      }, shown);
    }));
  };
  let entry;
  let adder;
  const take = () => {
    const text = desc.kind === "enum_list" ? desc.choices[Number(entry.value)] : entry.value.trim().replace(/\s+/g, " ");
    if (text === undefined || text === "") return;
    if (!items.includes(text)) items.push(text);
    if (desc.kind === "string_list") entry.value = "";
    paint();
    if (desc.kind === "enum_list") fill();
  };
  const fill = () => {
    entry.replaceChildren(...(desc.choices || []).filter((c) => !items.includes(c)).map((c) => el("option", { value: String(desc.choices.indexOf(c)) }, String(c))));
    adder.disabled = !entry.options.length;
  };
  if (desc.kind === "enum_list") {
    entry = el("select", { class: "sl-field__input", id, "aria-label": t("settings_new_item") });
    adder = button(t("settings_add"), "plain", take, { small: true, attrs: { "aria-label": rowName(t("settings_add"), opts.label) } });
    fill();
  } else {
    entry = el("input", { type: "text", class: "sl-field__input", id, "aria-label": t("settings_new_item") });
    entry.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); take(); } });
    adder = button(t("settings_add"), "plain", take, { small: true, attrs: { "aria-label": rowName(t("settings_add"), opts.label) } });
  }
  const adding = el("div", { class: "entry" }, desc.kind === "enum_list"
    ? el("span", { class: FIELD_FX }, el("span", { class: "sl-select" }, entry)) : fieldControl(entry), adder);
  paint();
  return { node: el("div", { class: "stack" }, chips, adding), labelFor: id, main: entry, read: () => ({ value: [...items] }) };
}

// A select for a key that must be one of `choices` (a dict whose keys reference a config list):
// "—" while none is chosen, a saved key outside them kept and marked not valid. Its value is the key.
// `taken(select)` names the keys other rows hold, left out of the options; `select.refill()` redraws.
function keySelect(choices, key, attrs, taken = () => []) {
  const select = el("select", { class: "sl-field__input", ...attrs });
  select.refill = () => {
    const current = select.options.length ? select.value : key;
    const used = taken(select);
    const stale = current !== "" && !choices.includes(current);
    select.replaceChildren(
      ...(current === "" ? [el("option", { value: "", selected: true }, "—")] : []),
      ...(stale ? [el("option", { value: current, selected: true, "data-invalid": "1" }, t("settings_choice_invalid", { value: current }))] : []),
      ...choices.filter((c) => c === current || !used.includes(c)).map((c) => el("option", { value: c, selected: c === current }, c)));
    if (stale) select.setAttribute("aria-invalid", "true"); else select.removeAttribute("aria-invalid");
  };
  select.refill();
  return select;
}

function dictControl(desc, id, opts) {
  const numeric = desc.kind === "number_dict";
  const entries = Object.entries(desc.value || {});
  let made = null;
  const keyBoxes = () => (made ? made.rows.map((r) => r.control.name) : []);
  const taken = (self) => keyBoxes().filter((b) => b !== self).map((b) => b.value);
  made = rowsControl(desc, id, opts, ([key, value], rid) => {
    const name = desc.choices
      ? keySelect(desc.choices, key, { id: rid + "-k", "aria-label": t("settings_dict_key") }, taken)
      : el("input", { type: "text", class: "sl-field__input", id: rid + "-k", value: key, "aria-label": t("settings_dict_key") });
    const valueDesc = { kind: numeric ? "number" : "text", ge: null, le: null, nullable: false, value };
    const control = numeric
      ? numberControl(valueDesc, rid + "-v", { label: t("settings_dict_value"), plain: true })
      : (() => { const c = textControl(valueDesc, rid + "-v"); c.main.setAttribute("aria-label", t("settings_dict_value")); return c; })();
    return {
      node: el("div", { class: "entry" }, fieldControl(desc.choices ? el("span", { class: "sl-select" }, name) : name), control.node),
      name, key: () => name.value.trim(), read: control.read,
    };
  }, () => ["", numeric ? null : ""], entries, false);
  if (desc.choices) {
    // a key picked, a row added or removed: every key select offers only the keys still free
    const refill = () => keyBoxes().forEach((b) => b.refill());
    made.node.addEventListener("change", refill);
    made.node.addEventListener("click", (ev) => { if (ev.target.closest("button")) refill(); });
    refill();
  }
  return {
    node: made.node,
    read: () => {
      const out = Object.create(null);
      for (const { control } of made.rows) {
        const key = control.key();
        const got = control.read();
        if (key === "" && (got.code || got.value === "")) continue;
        if (key === "" || SETTING_UNSAFE_KEYS.includes(key)) return { code: "key_invalid" };
        if (got.code) return got;
        if (Object.hasOwn(out, key)) return { code: "key_duplicate" };
        out[key] = got.value;
      }
      return { value: { ...out } };
    },
  };
}

function nullable(desc, ctl, id) {
  const off = el("input", { type: "checkbox", id: id + "-null", checked: desc.value === null });
  const sync = () => {
    for (const c of ctl.node.querySelectorAll("input, select, textarea, button")) c.disabled = off.checked;
  };
  off.addEventListener("change", sync);
  sync();
  return { ...ctl, node: el("div", { class: "stack" }, ctl.node, check(t("settings_null"), off)), read: () => (off.checked ? { value: null } : ctl.read()) };
}

// A control for the descriptor `desc` (a catalogue row, or one field of an entry to add).
function buildControl(desc, id, opts) {
  const kinds = {
    number: numberControl, int: numberControl, bool: boolControl, enum: enumControl, text: textControl,
    string_list: chipsControl, enum_list: chipsControl, tuple_list: tupleListControl,
    string_dict: dictControl, number_dict: dictControl,
    tuple: (d, i, o) => tupleControl(d, i, o, d.value),
  };
  const ctl = kinds[desc.kind](desc, id, opts);
  return desc.nullable && desc.kind !== "enum" ? nullable(desc, ctl, id) : ctl;
}

// The voice row of a realtime route (llm_routes.<name>.voice): its input picks from the voices
// known for the route's protocol and gets the route's preview button, both from GET /api/routes
// (the routes tab's picker), fetched once per settings view for all voice rows. A chat route's
// row, or a failed fetch, keeps the plain text field.
function routeVoiceExtras(path, input) {
  const name = SETTING_ROUTE_VOICE.exec(path)[1];
  const list = el("datalist", { id: input.id + "-voices" });
  input.setAttribute("list", list.id);
  const box = el("div", { class: "stack" }, list);
  if (!settingsState.routes) {
    settingsState.routes = api("GET", "/api/routes").catch((err) => { settingsState.routes = null; throw err; });
  }
  settingsState.routes.then((data) => {
    const route = data.routes.find((r) => r.name === name);
    if (!route || route.kind !== "realtime") return;
    state.routeVoices = data.voices || {};
    fillVoices(list, route.protocol);
    box.append(voicePreview(name, () => input.value.trim(), input.id));
  }).catch(() => {});
  return box;
}

// ---------------------------------------------------------------- rows

function settingTags(row, editable) {
  const source = state.strings["settings_source_" + row.source] || row.source;
  const tags = [el("span", { class: row.source === "runtime" ? "sl-tag" : "sl-tag sl-tag--plain" }, source)];
  if (row.restart) tags.push(el("span", { "data-restart-tag": "1" }, restartBadge()));
  if (row.admin_only) tags.push(el("span", { class: "sl-tag", title: t("settings_admin_hint") }, t("settings_admin")));
  if (row.private) tags.push(el("span", { class: "sl-tag sl-tag--plain" }, t("settings_private")));
  if (row.secret) tags.push(el("span", { class: "sl-tag sl-tag--plain" }, t("settings_secret")));
  if (!editable && !row.secret && !row.private) tags.push(el("span", { class: "sl-tag sl-tag--plain" }, t("settings_readonly")));
  return tags;
}

// The restart badge, linked to the Restart button while the robot offers one. Rebuilt in place by
// refreshSettings, so a row with unsaved edits is not rebuilt when that availability flips.
function restartBadge() {
  const badge = el("span", { class: "sl-badge sl-badge--warning" }, t("settings_restart_badge"));
  const name = rowName(t("settings_restart_badge"), t("settings_restart_goto")); // the badge's text first
  return canRestart() ? el("a", { href: "#settings-restart", class: "restart-link", onclick: focusRestart, "aria-label": name, title: t("settings_restart_goto") }, badge) : badge;
}

const canRestart = () => {
  const robot = settingsState.data && settingsState.data.robot;
  return !!robot && (robot.actions || []).includes("restart");
};

function focusRestart(ev) {
  ev.preventDefault();
  const btn = document.getElementById("settings-restart");
  if (!btn) return;
  if (btn.scrollIntoView) btn.scrollIntoView();
  btn.focus();
}

// The Restart RoboEmot action: PIN and a dialog that lists what the robot does, then the server
// answers before it restarts. The session ends with the process, so the page says to sign in again.
async function restartRobot(robot) {
  const effects = (robot.restart_effects || []).map((e) => t("settings_restart_effect_" + e.id, e.params));
  const done = await pinnedCall(t("settings_restart_message"), t("settings_restart_confirm"),
    (pin) => api("POST", "/api/robot/restart", { pin }), effects, t("settings_restart_title"));
  if (done) {
    settingsState.restartPending = false;
    settingsState.restarting = true;
    refreshSettings();
    notice(t("settings_restart_started"));
  }
}

// The action button, or nothing when the robot offers no restart. It stays disabled once a restart was accepted.
function restartButton() {
  if (!canRestart()) return [];
  const robot = settingsState.data.robot;
  const btn = button(t("settings_restart"), "plain", () => guarded(() => restartRobot(robot)), { small: true, attrs: { id: "settings-restart" } });
  btn.disabled = settingsState.restarting;
  return btn;
}

function isIdentity(node) {
  const parent = node.parent;
  if (!parent || parent.row.kind !== "keyed_list") return false;
  const name = node.row.path.slice(parent.row.path.length + 1).split(".").pop();
  return name === parent.row.key || (parent.row.key === "event" && name === "when");
}

const canEdit = (node) => {
  const row = node.row;
  return row.writable && !SETTING_CONTAINERS.includes(row.kind) && row.kind !== "json" && !isIdentity(node);
};

const labelOf = (node) => (node.parent ? node.row.path.slice(node.parent.row.path.length + 1) : node.row.path);

// A scheme the URL parser IDNA-encodes hosts for (written in two parts: the page holds no literal URL).
const HOST_PROBE = "http" + ":" + "//";

// scheme://host[:port] of a URL as the server writes it (lower case, no user info or path); "" if none.
function routeOrigin(url) {
  const m = /^([A-Za-z][A-Za-z0-9+.-]*):\/\/(?:[^/?#@]*@)?([^/?#]*)/.exec(typeof url === "string" ? url : "");
  if (!m || !m[2]) return "";
  // the host in its ASCII (punycode) form, as the server names it; the port text is kept as typed
  const hp = /^(\[[^\]]*\]|[^:]*)(:\d*)?$/.exec(m[2].toLowerCase());
  if (!hp) return "";
  let host = hp[1];
  try { host = new URL(HOST_PROBE + host).hostname; } catch (e) { return ""; }
  return m[1].toLowerCase() + "://" + host + (hp[2] || "");
}

// Runs a write behind the PIN dialog. Returns the response, or null when the dialog was cancelled.
async function pinnedCall(message, confirm, call, items, title) {
  let result = null;
  const done = await ask({
    title: title || t("settings_pin_title"), message, items, pin: true, confirm,
    run: async ({ pin }) => { result = await call(pin); },
  });
  return done ? result : null;
}

function writeNotice(result, verbKey) {
  if (!result.changed) { notice(t("settings_unchanged")); return; }
  const parts = [t(verbKey)];
  if (result.layer === "app") parts.push(t("settings_layer_app"));
  else if (result.layer === "runtime") parts.push(t("settings_layer_runtime"));
  if (result.persisted === false) parts.push(t("settings_not_persisted"));
  if (result.applied === false) parts.push(t("settings_not_applied"));
  if (result.restart_required) { settingsState.restartPending = true; parts.push(t("settings_restart_needed")); }
  notice(parts.join(" "), result.persisted === false || result.applied === false);
}

// Saves `changes` ([{path, value}]) as one all-or-nothing batch behind one PIN dialog, then announces
// it like a single save (layer, restart) and reloads the rows (`reload`: the settings view's, or the
// one of the tab that saved). A refusal leaves every path as it was. Returns the response, or null
// when the dialog was cancelled.
async function settingsBatchSave(message, changes, verbKey = "saved", reload = settingsReload) {
  const result = await pinnedCall(message, t("settings_save"),
    (pin) => api("POST", "/api/settings/batch", { changes, pin }));
  if (!result) return null;
  await settingsBatchDone(result, verbKey, reload);
  return result;
}

// After a batch save: the revealed private values it changed kept current, the notice (layer,
// restart) and the rows read again.
async function settingsBatchDone(result, verbKey, reload = settingsReload) {
  for (const r of result.results || []) {
    if (r.changed && revealedSettings.has(r.path)) revealedSettings.set(r.path, { ...revealedSettings.get(r.path), value: r.value });
  }
  writeNotice(result, verbKey);
  await reload(null);
}

// ---------------------------------------------------------------- voice provider switch

const VOICE_SWITCH_GROUP = "core-voice";
const VOICE_CUSTOM = "custom";

// GET /api/settings/voice, or null on a failure (an older server, no editor): the row is then not shown.
async function voiceSwitchFetch() {
  try { return await api("GET", "/api/settings/voice"); } catch (e) { return null; }
}

// The answer of the unrevealed GET as the page shows it once the private fields are revealed: the
// matched choice holds only while its private keys (`private_match`) equal the revealed values, which
// every save keeps current. So a reload after a save never mixes a revealed page with an unrevealed
// voice value. Without revealed values it is returned as it is.
function voiceRevealed(voice) {
  if (!voice || voice.revealed) return voice;
  const choice = voice.choices.find((c) => c.id === voice.value);
  const keys = choice ? choice.private_match || [] : [];
  if (!choice || !revealedSettings.size || !keys.every((p) => revealedSettings.has(p))) return voice;
  const wanted = new Map(choice.changes.map((c) => [c.path, c.value]));
  const same = keys.every((p) => revealedSettings.get(p).value === wanted.get(p));
  return { ...voice, revealed: true, value: same ? voice.value : VOICE_CUSTOM };
}

// The opt-in lines of a batch over `diff` (the batch preview's rows; `wanted`: path → new value):
// `onKey` names the opt-ins it turns on, `offKey` those it turns off (SPEC 12), each when there is one.
function optInLines(diff, wanted, onKey, offKey) {
  const optIns = (on) => diff.changes.filter((c) => c.opt_in && wanted.get(c.path) === on).map((c) => c.path);
  const parts = [];
  for (const [on, key] of [[true, onKey], [false, offKey]]) {
    const paths = optIns(on);
    if (paths.length) parts.push(t(key, { paths: paths.join(", ") }));
  }
  return parts;
}

// The confirmation text of a switch to `choice` over `diff`: the opt-ins it turns on or off, who
// receives the audio when the opt-in is on and the receiving route changes (even with no opt-in
// change), and the unaddressed audio when that consent turns on (SPEC 12).
function voiceSwitchMessage(choice, diff, wanted) {
  const changed = new Set(diff.changes.map((c) => c.path));
  const parts = [t("voice_switch_diff"), ...optInLines(diff, wanted, "voice_switch_opt_in", "voice_switch_opt_out")];
  const audioOn = wanted.get("privacy.realtime_audio") === true;
  if (audioOn && choice.audio_to && (changed.has("voice.realtime_route.route") || changed.has("voice.realtime_route.enabled"))) {
    parts.push(t("voice_switch_audio_to", { provider: choice.audio_to }));
  }
  if (wanted.get("privacy.realtime_audio_unaddressed") === true && changed.has("privacy.realtime_audio_unaddressed")) {
    parts.push(t("voice_switch_unaddressed"));
  }
  return parts.join(" ");
}

// One choice's name in the page language: the robot plugin words its own platform route.
function voiceChoiceText(choice) {
  if (choice.kind === "local") return t("voice_choice_local");
  if (choice.kind === "platform") return t("voice_choice_platform", { label: choice.label || choice.route, route: choice.route });
  return t("voice_choice_direct", { route: choice.route });
}

// The row at the top of the voice group: the current choice (or Custom) and every choice, the ones
// that cannot be picked now disabled with their reason. Picking one runs `voiceSwitch`.
function voiceSwitchRow(data) {
  const id = "voice-switch";
  const select = el("select", { id, class: "sl-field__input" },
    data.value === VOICE_CUSTOM ? el("option", { value: VOICE_CUSTOM, selected: true, disabled: true }, t("voice_choice_custom")) : [],
    data.choices.map((c) => el("option", { value: c.id, selected: c.id === data.value, disabled: !c.available },
      c.available ? voiceChoiceText(c)
        : t("voice_choice_unavailable", { choice: voiceChoiceText(c), reason: t("voice_reason_" + c.reason, { secret: c.secret || "" }) }))));
  select.addEventListener("change", async () => {
    const choice = data.choices.find((c) => c.id === select.value);
    select.value = data.value;
    if (choice) await voiceSwitch(choice);
  });
  return el("div", { class: "stack", "data-path": id }, field(id, t("voice_switch"), select,
    t("voice_switch_hint") + (data.revealed ? "" : " " + t("voice_switch_unrevealed"))));
}

// Switches the voice to `choice` behind one PIN, the changes and the privacy opt-ins shown first
// (settingsPreviewedSave). Returns the save's response, or null.
async function voiceSwitch(choice) {
  return settingsPreviewedSave({
    title: t("voice_switch_pin_title", { choice: voiceChoiceText(choice) }),
    changes: choice.changes, confirm: t("voice_switch_confirm"), same: t("voice_switch_same"),
    message: (diff, wanted) => voiceSwitchMessage(choice, diff, wanted),
  });
}

// Saves `opts.changes` behind one PIN with what changes shown first: the PIN dialog runs the batch
// preview, a second dialog (`opts.title`) lists each change and `opts.message(diff, wanted)` (the
// opt-ins it turns on or off, SPEC 12), and its confirm (`opts.confirm`) saves the batch with the
// same PIN. The PIN lives only in this call; a save refused for the PIN starts again at the PIN
// dialog. `opts.same` is said when nothing would change; `opts.reload` reads the rows again after
// the save (default: the settings view's). Returns the save's response, or null.
async function settingsPreviewedSave(opts) {
  const { title, changes } = opts;
  let held = null;
  const diff = await pinnedCall(t("voice_switch_pin_message"), t("voice_switch_show"), async (pin) => {
    const result = await api("POST", "/api/settings/batch/preview", { changes, pin });
    held = pin;
    return result;
  }, null, title);
  try {
    if (!diff) return null;
    if (!diff.changes.length) { notice(opts.same); return null; }
    const wanted = new Map(changes.map((c) => [c.path, c.value]));
    const items = diff.changes.map((c) => {
      const line = t("voice_switch_line", { path: c.path, old: formatValue(c.old), new: formatValue(wanted.get(c.path)) });
      return c.restart ? line + " (" + t("settings_restart_badge") + ")" : line;
    });
    const message = opts.message(diff, wanted);
    let result = null;
    let again = false;
    const done = await ask({ title, message, items, confirm: opts.confirm,
      run: async () => {
        try {
          result = await api("POST", "/api/settings/batch", { changes, pin: held });
        } catch (err) {
          if (err.message !== "bad_pin") throw err;
          again = true;
        }
      } });
    if (again) { held = null; return settingsPreviewedSave(opts); }
    if (!done || !result) return null;
    await settingsBatchDone(result, "saved", opts.reload);
    return result;
  } finally {
    held = null;
  }
}

function settingLeaf(node) {
  const row = node.row;
  const hidden = settingHidden(row);
  const editable = canEdit(node) && !hidden;
  const id = nextSettingId();
  const ctl = editable ? buildControl(row.secret ? { ...row, value: "" } : row, id, { label: labelOf(node) }) : null;
  if (ctl && row.secret && ctl.main) ctl.main.setAttribute("placeholder", "***");
  const failure = el("p", { class: "sl-field__error", id: id + "-err", role: "alert", hidden: true });
  const name = el("code", { class: "sl-code" }, labelOf(node));
  const title = ctl && ctl.labelFor
    ? el("label", { class: "sl-field__label", for: ctl.labelFor }, name)
    : el("span", { class: "sl-field__label" }, ctl && ctl.ownsLabel ? [] : name);
  const head = el("div", { class: "row" }, title, settingTags(row, editable));
  const parts = [head];
  if (row.description) parts.push(el("p", { class: "hint", id: id + "-d" }, row.description));
  if (ctl && row.secret) parts.push(el("p", { class: "hint" }, t("settings_write_only_hint")));
  if (hidden) {
    parts.push(el("p", { class: "hint setting-value" }, t("settings_hidden")),
      el("div", { class: "row" }, button(t("settings_reveal"), "plain", () => guarded(revealSettings), { small: true })));
  } else if (!ctl) {
    const shown = row.secret ? "***" : row.value === null && !row.writable ? t("settings_not_measured") : null;
    parts.push(row.kind === "json" && !row.secret
      ? el("pre", { class: "pre-scroll setting-json setting-value" }, JSON.stringify(row.value, null, 2))
      : el("p", { class: "setting-value" }, shown === null ? formatValue(row.value) : shown));
    if (row.kind === "json" && !row.secret && row.writable) parts.push(el("p", { class: "hint" }, t("settings_json_readonly")));
  } else {
    parts.push(ctl.node);
    if (SETTING_ROUTE_VOICE.test(row.path) && ctl.main) parts.push(routeVoiceExtras(row.path, ctl.main));
    const first = ctl.main || firstControl(ctl.node);
    const described = describedIds(row, ctl, id);
    if (first && described.length) first.setAttribute("aria-describedby", described.join(" "));
    if (!row.secret && JSON.stringify(row.default) !== JSON.stringify(row.value) && row.default !== null) {
      parts.push(el("p", { class: "hint" }, t("settings_default") + ": " + clip(formatValue(row.default))));
    }
    parts.push(failure, settingActions(node, ctl, failure));
  }
  const leaf = el("div", { class: "setting stack", "data-path": row.path, "data-source": row.source }, parts);
  if (ctl) editedMarker(leaf, head, ctl);
  return leaf;
}

// Marks a leaf whose control holds an unsaved edit (each field has its own Save): a kit tag in its
// tag row and data-dirty on the row, both gone when the value is back to the stored one; a save
// rebuilds the row. Nothing is announced. The control's first reading is the stored value, so a
// value it cannot read (a choice no longer offered) is no edit until it is changed. Chips and rows
// change on click and Enter, not only on input.
function editedMarker(leaf, head, ctl) {
  const stored = JSON.stringify(ctl.read());
  const tag = el("span", { class: "sl-tag", "data-edited": "1" }, t("settings_edited"));
  const check = () => {
    const dirty = JSON.stringify(ctl.read()) !== stored;
    leaf.toggleAttribute("data-dirty", dirty);
    if (dirty && !tag.isConnected) head.append(tag);
    if (!dirty) tag.remove();
  };
  for (const kind of ["input", "change", "click", "keydown"]) leaf.addEventListener(kind, check);
}

// The ids that describe a leaf's control: its description, then what the control adds (the limits line).
function describedIds(row, ctl, id) {
  return [row.description ? id + "-d" : null, ...(ctl.describedBy || [])].filter(Boolean);
}

function settingActions(node, ctl, failure) {
  const row = node.row;
  const described = describedIds(row, ctl, failure.id.replace(/-err$/, ""));
  const mark = (code) => {
    failure.hidden = !code;
    failure.textContent = !code ? "" : (code === "value_range" ? rangeError(row) : t("err_" + code));
    const target = ctl.main || firstControl(ctl.node);
    if (!target) return;
    const ids = code ? [...described, failure.id] : described;
    if (code) target.setAttribute("aria-invalid", "true"); else target.removeAttribute("aria-invalid");
    if (ids.length) target.setAttribute("aria-describedby", ids.join(" ")); else target.removeAttribute("aria-describedby");
  };
  const save = async () => {
    const out = ctl.read();
    mark(out.code || null);
    if (out.code) return;
    if (row.secret ? out.value === "" : JSON.stringify(out.value) === JSON.stringify(row.value)) { notice(t("settings_unchanged")); return; }
    const moving = SETTING_ROUTE_URL.test(row.path) && routeOrigin(out.value) !== routeOrigin(row.secret ? "" : row.value);
    let ack = moving && routeOrigin(out.value) ? routeOrigin(out.value) : null;
    const message = ack ? t("settings_route_move_message", { host: ack }) : row.path;
    const result = await pinnedCall(message, t("settings_save"), async (pin) => {
      try {
        return await api("POST", "/api/settings", { path: row.path, value: out.value, pin, ...(ack ? { ack_endpoint: ack } : {}) });
      } catch (err) {
        if (err.message === "endpoint_ack_required" && err.endpoint) ack = err.endpoint;
        if (err.message === "value_range") err.text = rangeError(row); // the same words as the check above
        throw err;
      }
    });
    if (!result) return;
    if (revealedSettings.has(row.path) && result.changed) {
      revealedSettings.set(row.path, { ...revealedSettings.get(row.path), value: out.value });
    }
    if (result.changed && row.path === SETTING_LANGUAGE) { await settingsRelanguage(result, "saved", row.path); return; }
    writeNotice(result, "saved");
    await settingsReload(result.changed ? row.path : null);
  };
  const reset = async () => {
    const result = await pinnedCall(row.path, t("settings_reset_layer"),
      (pin) => api("POST", "/api/settings/reset", { path: row.path, pin }));
    if (!result) return;
    if (revealedSettings.has(row.path) && result.changed) {
      revealedSettings.set(row.path, { ...revealedSettings.get(row.path), value: result.value });
    }
    if (result.changed && row.path === SETTING_LANGUAGE) { await settingsRelanguage(result, "settings_reset_done", row.path); return; }
    writeNotice(result, "settings_reset_done");
    await settingsReload(row.path);
  };
  const named = (label) => ({ small: true, attrs: { "aria-label": rowName(label, row.path) } });
  const actions = [button(t("settings_save"), "primary", () => guarded(save), named(t("settings_save")))];
  if (row.source === "runtime") {
    actions.push(button(t("settings_reset_layer"), "plain", () => guarded(reset), named(t("settings_reset_layer"))));
  }
  return el("div", { class: "row" }, actions);
}

// ---------------------------------------------------------------- containers (entries)

function entryKeys(node) {
  return Array.isArray(node.row.value) ? node.row.value.map(String) : [];
}

// The entry a kid belongs to: the longest entry key that is a path prefix (keys `a` and `a.b` can both exist).
function entryOf(node, path) {
  const base = node.row.path + ".";
  return entryKeys(node)
    .filter((key) => path === base + key || path.startsWith(base + key + "."))
    .sort((a, b) => b.length - a.length)[0];
}

function entryKids(node, key) {
  return node.kids.filter((k) => entryOf(node, k.row.path) === key);
}

// A nested, lazily filled disclosure: `fill()` builds the body the first time it is opened.
function nestedDisclosure(openKey, title, fill) {
  const id = nextSettingId();
  const body = el("div", { id, class: "stack nested", hidden: true });
  const toggle = el("button", { type: "button", class: "sl-disclosure", "aria-expanded": "false", "aria-controls": id }, title);
  let filled = false;
  const fillOnce = () => {
    if (filled) return;
    filled = true;
    body.replaceChildren(...fill());
  };
  toggle.addEventListener("click", () => {
    const on = toggle.getAttribute("aria-expanded") !== "true";
    if (on) { fillOnce(); settingsState.open.add(openKey); } else settingsState.open.delete(openKey);
    setDisclosure(toggle, body, on);
  });
  if (settingsState.open.has(openKey)) { // restored while the view draws: shown at once
    fillOnce();
    toggle.setAttribute("aria-expanded", "true");
    body.hidden = false;
  }
  return { toggle, body };
}

function entryBlock(node, key) {
  const kids = entryKids(node, key);
  const identity = kids.find((k) => isIdentity(k));
  const title = identity && identity.row.value ? key + " · " + formatValue(identity.row.value) : key;
  const { toggle, body } = nestedDisclosure("entry:" + node.row.path + "." + key, title, () => kids.map(settingNode));
  const removable = SETTING_ENTRY_KINDS.includes(node.row.kind) && !node.row.secret && (node.row.removable || []).includes(key);
  const path = node.row.path + "." + key;
  const remove = removable
    ? button(t("settings_remove_entry"), "danger", () => guarded(async () => {
      const result = await pinnedCall(path, t("settings_remove_entry"),
        (pin) => api("POST", "/api/settings/entry/remove", { path, pin }));
      if (!result) return;
      revealedSettings = new Map();
      writeNotice(result, "settings_entry_removed");
      await settingsReload(null);
    }), { small: true, attrs: { "aria-label": rowName(t("settings_remove_entry"), path) } })
    : [];
  return el("div", { class: "entry-block stack", "data-entry": path }, el("div", { class: "row" }, el("h4", { class: "setting-entry" }, toggle), remove), body);
}

// The form that adds an entry, built from the container's `entry` descriptors (paths relative to the entry).
function addEntryForm(node) {
  const row = node.row;
  const keyed = row.kind === "keyed_list";
  const failure = el("p", { class: "sl-field__error", role: "alert", hidden: true, id: nextSettingId() + "-err" });
  const id = nextSettingId();
  const free = row.choices ? row.choices.filter((c) => !entryKeys(node).includes(c)) : null;
  const name = keyed ? null : free
    ? keySelect(free, "", { id: id + "-name", required: true })
    : el("input", { type: "text", class: "sl-field__input", id: id + "-name", required: true });
  const fixed = (row.entry || []).filter((e) => (e.kind === "json" && !e.secret) || settingFixed(e));
  const fields = (row.entry || []).filter((e) => !e.secret && e.kind !== "json" && !settingFixed(e) && !SETTING_CONTAINERS.includes(e.kind))
    .map((e) => ({ desc: e, ctl: buildControl(e, id + "-" + settingsState.serial++, { label: e.path }) }));
  const show = (code) => { failure.hidden = !code; failure.textContent = code ? t("err_" + code) : ""; };
  const submit = () => guarded(async () => {
    const value = {};
    for (const e of fixed) setNested(value, e.path, e.value);
    for (const { desc, ctl } of fields) {
      const out = ctl.read();
      if (out.code) { show(out.code); return; }
      setNested(value, desc.path, out.value);
    }
    const key = keyed ? undefined : name.value.trim();
    if (!keyed && key === "") { show("key_invalid"); return; }
    show(null);
    const body = keyed ? { path: row.path, value } : { path: row.path, key, value };
    const result = await pinnedCall(row.path, t("settings_add_entry"), (pin) => api("POST", "/api/settings/entry", { ...body, pin }));
    if (!result) return;
    revealedSettings = new Map();
    writeNotice(result, "settings_entry_added");
    await settingsReload(null);
  });
  return el("div", { class: "stack" },
    name ? field(id + "-name", t("settings_entry_name"), name) : [],
    fields.map(({ desc, ctl }) => el("div", { class: "stack", role: "group", "aria-label": desc.path },
      ctl.labelFor ? el("label", { class: "sl-field__label", for: ctl.labelFor }, el("code", { class: "sl-code" }, desc.path))
        : el("span", { class: "sl-field__label" }, ctl.ownsLabel ? [] : el("code", { class: "sl-code" }, desc.path)),
      ctl.node)),
    failure, el("div", { class: "row" }, button(t("settings_add_entry"), "primary", submit,
      { small: true, attrs: { "aria-label": rowName(t("settings_add_entry"), row.path) } })));
}

function settingContainer(node) {
  const row = node.row;
  const hidden = settingHidden(row);
  const addable = !hidden && !row.secret && SETTING_ENTRY_KINDS.includes(row.kind) && row.entry;
  const parts = [el("div", { class: "row" }, el("code", { class: "sl-code" }, labelOf(node)), settingTags(row, true))];
  if (row.description) parts.push(el("p", { class: "hint" }, row.description));
  if (hidden) {
    parts.push(el("p", { class: "hint setting-value" }, t("settings_hidden")),
      el("div", { class: "row" }, button(t("settings_reveal"), "plain", () => guarded(revealSettings), { small: true })));
  } else {
    const keys = entryKeys(node);
    parts.push(keys.length ? keys.map((key) => entryBlock(node, key)) : el("p", { class: "hint" }, t("settings_no_entries")));
    if (addable) {
      const { toggle, body } = nestedDisclosure("add:" + row.path, t("settings_add_entry"), () => [addEntryForm(node)]);
      parts.push(el("div", { class: "stack" }, toggle, body));
    }
  }
  return el("div", { class: "setting stack", "data-path": row.path, "data-source": row.source }, parts);
}

// A leaf is rebuilt only when what it renders from changed (its descriptor, its place, reveal and restart state),
// so a reload after a save leaves the other rows' unsaved edits in place.
function cachedLeaf(node) {
  const sig = JSON.stringify([node.row, settingHidden(node.row), node.parent && [node.parent.row.path, node.parent.row.key]]);
  const kept = settingsState.leaves.get(node.row.path);
  if (kept && kept.sig === sig) return kept.node;
  const built = settingLeaf(node);
  settingsState.leaves.set(node.row.path, { sig, node: built });
  return built;
}

const settingNode = (node) => (SETTING_CONTAINERS.includes(node.row.kind) ? settingContainer(node) : cachedLeaf(node));

// ---------------------------------------------------------------- reveal and reload

// The same PIN also reads the voice switch matched on the privacy opt-ins (private, SPEC 12).
async function revealSettings() {
  let voice = null;
  const result = await pinnedCall(t("settings_reveal_message"), t("settings_reveal"), async (pin) => {
    const fields = await api("POST", "/api/settings/reveal", { pin });
    if (settingsState.voice) voice = await api("POST", "/api/settings/voice", { pin }).catch(() => null);
    return fields;
  });
  if (!result) return;
  revealedSettings = new Map(result.fields.map((f) => [f.path, f]));
  if (voice) settingsState.voice = voice;
  settingsApplyModel(settingsState.data);
  refreshSettings();
}

async function settingsReload(changedPath) {
  const current = viewToken();
  if (changedPath) settingsState.leaves.delete(changedPath);
  const [data, voice] = await Promise.all([api("GET", "/api/settings"), voiceSwitchFetch()]);
  if (!current()) return; // a new settings view or a logout replaced the groups this answer was for
  settingsState.data = data;
  settingsState.voice = voiceRevealed(voice);
  settingsApplyModel(settingsState.data);
  refreshSettings();
  if (changedPath) settingsFocus(changedPath);
}

// After a write of the page language: the whole page is drawn again in it (the shell, the tab names,
// this view; app.js `relanguage`), then the result is announced in the new language. The kept rows
// carry text in the old language, so they are dropped; the filter and the open groups stay.
async function settingsRelanguage(result, verbKey, path) {
  settingsState.leaves = new Map();
  await relanguage();
  writeNotice(result, verbKey);
  refreshSettings();
  settingsFocus(path);
}

// Moves the focus to the first control of the row at `path` and marks its name as just saved.
function settingsFocus(path) {
  const shown = document.querySelector('[data-path="' + CSS.escape(path) + '"]');
  const focus = shown && shown.querySelector("input, select, textarea, button");
  if (focus) focus.focus();
  const name = shown && shown.querySelector(".sl-code");
  if (name && window.roboemotFx) {
    try { window.roboemotFx.burst(name); } catch (e) { /* effects are optional */ }
  }
}

function settingsApplyModel(data) {
  const live = new Set([...data.fields, ...(data.robot ? data.robot.fields : [])].map((f) => f.path));
  for (const path of settingsState.leaves.keys()) if (!live.has(path) && !revealedSettings.has(path)) settingsState.leaves.delete(path);
  const core = settingsSections(settingsTree(data.fields), "core", null);
  const robot = data.robot ? settingsSections(settingsTree(data.robot.fields), "robot", data.robot) : [];
  const by = new Map([...core, ...robot].map((s) => [s.id, s]));
  for (const g of settingsState.groups) {
    const section = by.get(g.id);
    g.nodes = section ? section.nodes : [];
    g.shown = null;
    g.cache = new Map();
  }
}

// ---------------------------------------------------------------- groups, search, nav

// Rows are built once per catalogue load and kept by path, so unsaved edits survive a collapse or a filter change.
function cachedRow(g, node) {
  if (!g.cache.has(node.row.path)) g.cache.set(node.row.path, settingNode(node));
  return g.cache.get(node.row.path);
}

function refreshGroup(g) {
  const words = settingsState.query.toLowerCase().split(/\s+/).filter(Boolean);
  const flagged = settingsState.changedOnly || settingsState.nullOnly;
  const filtering = words.length > 0 || flagged;
  const hits = g.nodes.filter((n) => nodeMatches(n, words, settingsState.changedOnly, settingsState.nullOnly));
  g.count.textContent = String(hits.length);
  g.navCount.textContent = String(hits.length);
  const gone = filtering && hits.length === 0;
  g.section.hidden = gone;
  g.navItem.hidden = gone;
  const auto = filtering && hits.length > 0 && (flagged || settingsState.query.trim().length >= SETTING_SEARCH_MIN_CHARS);
  const manual = settingsState.open.has(g.id);
  const open = !gone && !settingsState.collapsed.has(g.id) && (manual || auto);
  g.toggle.setAttribute("aria-expanded", String(open));
  g.body.hidden = !open;
  if (!open) return hits.length;
  // The cap applies to the basic rows only; the fold holds every advanced hit and builds its rows
  // only while it is open.
  const basic = hits.filter((n) => !n.row.advanced);
  const advanced = hits.filter((n) => n.row.advanced);
  const capped = !manual && !g.showAll && basic.length > SETTING_AUTO_OPEN_MAX;
  const shownBasic = capped ? basic.slice(0, SETTING_AUTO_OPEN_MAX) : basic;
  const dirty = advanced.some((n) => rowDirty(g, n));
  const foldOpen = advancedOpen(g, advanced, auto, dirty);
  const key = [...shownBasic, ...advanced].map((n) => n.row.path).join("|") + (capped ? "+" : "") +
    (foldOpen ? "^" : "") + (dirty ? "*" : "");
  if (g.shown !== key) {
    g.shown = key;
    const more = capped
      ? [el("div", { class: "row" }, button(t("settings_show_all", { n: basic.length }), "plain", () => { g.showAll = true; refreshGroup(g); },
        { small: true, attrs: { "aria-label": rowName(t("settings_show_all", { n: basic.length }), g.title) } }))]
      : [];
    const lead = g.id === VOICE_SWITCH_GROUP && settingsState.voice ? [voiceSwitchRow(settingsState.voice), el("hr", { class: "sl-rule" })] : [];
    const rows = (nodes) => nodes.map((n, i) => [i ? el("hr", { class: "sl-rule" }) : [], cachedRow(g, n)]).flat();
    const fold = advanced.length
      ? [shownBasic.length ? el("hr", { class: "sl-rule" }) : [], advancedFold(g, advanced.length, foldOpen, dirty, () => rows(advanced))]
      : [];
    g.body.replaceChildren(...lead, ...rows(shownBasic), ...more, ...fold);
  }
  return hits.length;
}

// A row of `g` built earlier that holds an unsaved edit (`editedMarker` sets data-dirty).
function rowDirty(g, node) {
  const built = g.cache.get(node.row.path);
  return Boolean(built && (built.hasAttribute("data-dirty") || built.querySelector("[data-dirty]")));
}

// Whether the Advanced fold of `g` is open: opened by hand, by a search or filter that hits an
// advanced row (`auto`), by an advanced row with a runtime value, or while one of its rows holds an
// unsaved edit (`dirty`). Closed by hand wins; the toggle then marks the unsaved edit.
function advancedOpen(g, advanced, auto, dirty) {
  const id = SETTING_ADVANCED + g.id;
  if (!advanced.length || settingsState.collapsed.has(id)) return false;
  return settingsState.open.has(id) || auto || dirty || advanced.some(nodeRuntime);
}

// Records a hand open or close of the Advanced fold of `g`; a later filter change clears a close.
function setFold(g, on) {
  const id = SETTING_ADVANCED + g.id;
  if (on) { settingsState.open.add(id); settingsState.collapsed.delete(id); }
  else { settingsState.open.delete(id); settingsState.collapsed.add(id); }
}

// The closed-by-default disclosure that holds a group's advanced rows. `fill()` builds the rows
// only while it is open; a closed fold with an unsaved edit inside shows the edited tag. A toggle
// records the choice and redraws the group.
function advancedFold(g, count, open, dirty, fill) {
  const id = "adv-" + g.id;
  const toggle = el("button", { type: "button", class: "sl-disclosure", id: id + "-toggle", "aria-expanded": String(open), "aria-controls": id },
    t("settings_advanced"), el("span", { class: "sl-nav__count" }, String(count)));
  const edited = dirty && !open ? el("span", { class: "sl-tag", "data-edited": "1" }, t("settings_edited")) : [];
  toggle.addEventListener("click", () => {
    setFold(g, !open);
    refreshGroup(g);
    const again = document.getElementById(id + "-toggle");
    if (again) again.focus();
    const shown = document.getElementById(id); // the redraw built a new body
    if (!open && shown && !shown.hidden) dissolveBody(shown);
  });
  const body = el("div", { class: "stack nested", id, hidden: !open }, open ? fill() : []);
  return el("div", { class: "stack", "data-advanced": g.id }, el("div", { class: "row" }, el("h4", { class: "setting-entry" }, toggle), edited), body);
}

function refreshSettings() {
  const total = settingsState.groups.reduce((sum, g) => sum + refreshGroup(g), 0);
  for (const head of settingsState.navHeads) head.node.hidden = head.groups.every((g) => g.navItem.hidden);
  const status = document.getElementById("settings-count");
  if (status) status.textContent = tn("settings_matches", total);
  const actions = document.getElementById("settings-robot-actions");
  if (actions) actions.replaceChildren(restartButton());
  for (const tag of document.querySelectorAll("[data-restart-tag]")) tag.replaceChildren(restartBadge());
  const hint = document.getElementById("settings-restart-hint");
  if (hint) hint.textContent = t(settingsState.restartPending ? "settings_restart_pending" : "settings_restart_hint");
  focusBack();
}

// The body of a group or Advanced fold that a click just opened, after its redraw.
function dissolveBody(body) {
  withMotion((motion) => motion.dissolveIn(body, "disclosure"), () => {});
}

// Redraws `g` after a click on it: a body that the click opened dissolves in.
function refreshClicked(g) {
  const closed = g.body.hidden;
  refreshGroup(g);
  if (closed && !g.body.hidden) dissolveBody(g.body);
}

function settingsGroup(section) {
  const id = "grp-" + section.id;
  const count = el("span", { class: "sl-nav__count" }, "0");
  const navCount = el("span", { class: "sl-nav__count" }, "0");
  const body = el("div", { class: "stack", id: id + "-body", hidden: true });
  const toggle = el("button", { type: "button", class: "sl-disclosure", id, "aria-expanded": "false", "aria-controls": id + "-body" },
    el("code", { class: "sl-code" }, section.title), count);
  const navItem = el("button", { type: "button", class: "sl-nav__item", "data-group": section.id }, section.title, navCount);
  const g = { id: section.id, title: section.title, scope: section.scope, purpose: section.purpose, nodes: section.nodes, count, navCount, body, toggle, navItem, shown: null, cache: new Map(), showAll: false,
    section: el("section", { class: "sl-card settings-group" }, el("h3", { class: "setting-group" }, toggle), body) };
  toggle.addEventListener("click", () => {
    const on = toggle.getAttribute("aria-expanded") !== "true";
    if (on) { settingsState.open.add(g.id); settingsState.collapsed.delete(g.id); }
    else { settingsState.open.delete(g.id); settingsState.collapsed.add(g.id); }
    refreshClicked(g);
  });
  navItem.addEventListener("click", () => {
    settingsState.open.add(g.id);
    settingsState.collapsed.delete(g.id);
    for (const other of settingsState.groups) other.navItem.removeAttribute("aria-current");
    navItem.setAttribute("aria-current", "true");
    refreshClicked(g);
    if (g.section.scrollIntoView) g.section.scrollIntoView();
    toggle.focus();
  });
  return g;
}

function settingsToolbar() {
  const query = el("input", { type: "search", id: "settings-search", class: "sl-field__input", value: settingsState.query, autocomplete: "off" });
  query.addEventListener("input", () => {
    clearTimeout(settingsState.timer);
    settingsState.timer = setTimeout(() => {
      settingsState.query = query.value;
      settingsState.collapsed.clear();
      for (const g of settingsState.groups) g.showAll = false;
      refreshSettings();
    }, SETTING_SEARCH_DEBOUNCE_MS);
  });
  const filter = (id, flag) => {
    const box = el("input", { type: "checkbox", id, checked: settingsState[flag] });
    box.addEventListener("change", () => {
      settingsState[flag] = box.checked;
      settingsState.collapsed.clear();
      refreshSettings();
    });
    return box;
  };
  return el("div", { class: "stack" },
    field("settings-search", t("settings_search"), query, t("settings_search_hint")),
    el("div", { class: "row" }, check(t("settings_changed_only"), filter("settings-changed", "changedOnly")),
      check(t("settings_null_only"), filter("settings-null", "nullOnly")),
      el("p", { class: "hint", id: "settings-count", role: "status", "aria-live": "polite" })));
}

// Draws the Settings tab. Only the latest view draws (`newView`, app.js): two overlapping calls (the tab
// clicked twice, or left and reopened while the catalogue loads) would each append a full view, and the
// second would move the cached leaf rows out of the first, leaving its group bodies with bare separators.
async function settingsView() {
  const current = newView();
  const view = document.getElementById("view");
  view.replaceChildren();
  settingsState.routes = null; // the voice rows fetch the routes again, once for the view
  const [data, voice] = await Promise.all([api("GET", "/api/settings"), voiceSwitchFetch()]);
  if (!current()) return;
  view.replaceChildren();
  settingsState.data = data;
  settingsState.voice = voiceRevealed(voice);
  const robot = data.robot || null;
  const sections = [
    ...settingsSections(settingsTree(data.fields), "core", null),
    ...(robot ? settingsSections(settingsTree(robot.fields), "robot", robot) : []),
  ];
  settingsState.groups = sections.map(settingsGroup);
  const hook = el("p", { class: "hint", id: "settings-restart-hint" });
  const intro = card(t("tab_settings"), t("tab_settings"), el("p", { class: "hint" }, t("settings_intro")), settingsToolbar(), hook);
  if (!sections.length) {
    view.append(intro, empty(t("tab_settings"), t("settings_none")));
    refreshSettings();
    return;
  }
  const coreGroups = settingsState.groups.filter((g) => g.scope === "core");
  const robotGroups = settingsState.groups.filter((g) => g.scope === "robot");
  const purposes = [...new Set(coreGroups.map((g) => g.purpose))];
  const heads = purposes.map((p) => ({ node: el("div", { class: "sl-nav__group" }, t("settings_purpose_" + p)), groups: coreGroups.filter((g) => g.purpose === p) }));
  if (robot) heads.push({ node: el("div", { class: "sl-nav__group" }, robot.title), groups: robotGroups });
  settingsState.navHeads = heads;
  const nav = el("nav", { class: "sl-nav settings-nav", "aria-label": t("settings_nav") },
    heads.map((h) => [h.node, h.groups.map((g) => g.navItem)]));
  const groups = el("div", { class: "stack", id: "settings-groups" }, settingsState.groups.map((g) => g.section));
  const robotActions = robot ? el("div", { class: "row", id: "settings-robot-actions" }) : [];
  view.append(intro, robotActions, el("div", { class: "settings-layout" }, nav, groups));
  refreshSettings();
}
