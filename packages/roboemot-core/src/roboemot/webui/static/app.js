"use strict";
// RoboEmot web UI on the vendored Sondalab kit. All text goes through textContent: names from the
// registry are never HTML. Styles are set through the CSSOM only (the CSP forbids style attributes).

const ROUTES_POLL_MS = 2000;
const state = { strings: {}, lang: undefined, csrf: null, session: {}, tab: "enroll", timer: null, form: null, view: 0 };

// #view has one owner: the latest view. A view takes `newView()` before its first await and draws
// nothing once a later view, a tab switch, login or logout took #view (`current()` is false); an action
// inside a view takes `viewToken()`, which does not take #view from the view it acts in.
function newView() {
  state.view += 1;
  return viewToken();
}

function viewToken() {
  const mine = state.view;
  return () => mine === state.view;
}

const t = (key, vars) => {
  let text = state.strings[key] || key;
  for (const [k, v] of Object.entries(vars || {})) text = text.replace("{" + k + "}", () => String(v));
  return text;
};

// `key` for the count `n`, which fills {n}: `key_one` when n is 1 and the page has it. English and
// Italian both have exactly two forms, one and other; a key with no `_one` reads well for any n.
function tn(key, n, vars) {
  const one = key + "_one";
  return t(n === 1 && Object.prototype.hasOwnProperty.call(state.strings, one) ? one : key, Object.assign({ n }, vars));
}

// A server code in the page language: the string `prefix + code` (spaces and dashes as "_") when
// the page has one, else the code as it is (a name the owner chose, such as a custom label).
function word(prefix, code) {
  const key = prefix + String(code).replace(/[ -]/g, "_");
  return Object.prototype.hasOwnProperty.call(state.strings, key) ? state.strings[key] : String(code);
}

// A date (ms, ISO text or Date) in the page language, not the browser's; `timeOnly` drops the day.
function when(value, timeOnly) {
  const d = new Date(value);
  return timeOnly ? d.toLocaleTimeString(state.lang) : d.toLocaleString(state.lang);
}

// A number in the page language with exactly `digits` decimals ("0,62" on an Italian page, where
// toFixed wrote "0.62"); `signed` puts "+" before a positive value and no sign on zero. No
// thousands separator: "1500 MHz" as before, where "1.500" would read as one and a half. One
// formatter per language, digit count and sign rule, kept: the Live tab formats every second.
const numberFormats = new Map();
function num(value, digits, signed) {
  const key = state.lang + "|" + digits + "|" + Boolean(signed);
  if (!numberFormats.has(key)) {
    numberFormats.set(key, new Intl.NumberFormat(state.lang, {
      minimumFractionDigits: digits, maximumFractionDigits: digits, signDisplay: signed ? "exceptZero" : "auto", useGrouping: false,
    }));
  }
  return numberFormats.get(key).format(value);
}

// A number the server sent, in the page language with the decimals String(value) shows ("51,2" on
// an Italian page where String wrote "51.2", "8" stays "8"): the server rounds, the page does not.
// Anything that is not a finite number (null, a text) comes out as String writes it, as before.
function numAsSent(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return String(value);
  const text = String(value);
  const dot = text.indexOf(".");
  return /e/i.test(text) ? text : num(value, dot < 0 ? 0 : text.length - dot - 1);
}

// The only text the page holds itself, for when it cannot load its strings: the same keys and
// texts as webui/strings.py (tests/test_webui_page.py checks that they match).
const PAGE_HELD = {
  en: { err_unreachable: "Cannot reach the robot.", notice_dismiss: "Dismiss", retry: "Try again" },
  it: { err_unreachable: "Impossibile raggiungere il robot.", notice_dismiss: "Chiudi", retry: "Riprova" },
};

// `key` from the loaded strings, else from PAGE_HELD in the page (or browser) language.
function held(key) {
  if (state.strings[key]) return state.strings[key];
  const lang = state.lang || String(navigator.language || "").slice(0, 2);
  return (PAGE_HELD[lang] || PAGE_HELD.en)[key];
}

function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "class") node.className = v;
    else if (k === "style") for (const [name, value] of Object.entries(v)) node.style.setProperty(name, value);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v !== null && v !== undefined) node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) node.append(c instanceof Node ? c : document.createTextNode(c));
  return node;
}

// ---------------------------------------------------------------- kit building blocks

const PRESS = " sl-fx-press";
const BUTTONS = {
  primary: "sl-btn sl-btn--primary" + PRESS,
  danger: "sl-btn sl-btn--ghost sl-btn--danger" + PRESS,
  plain: "sl-btn sl-btn--ghost" + PRESS,
};

// Aurora means attention lives here: the focused field, the selected tab, work that is running.
// The state itself stays in the markup (aria-busy, text); the light only renders it.
const FIELD_FX = "sl-field__control sl-fx-aurora sl-fx-aurora--field";

function busy(node, on) {
  if (!on) return node;
  node.classList.add("sl-fx-aurora", "sl-fx-aurora--wide");
  node.setAttribute("data-sl-fx-live", "busy");
  node.setAttribute("aria-busy", "true");
  return node;
}

function button(label, kind, onclick, extra) {
  const small = extra && extra.small ? " sl-btn--sm" : "";
  const props = Object.assign({ type: "button", class: BUTTONS[kind || "plain"] + small, onclick: onclick }, extra && extra.attrs);
  return el("button", props, label);
}

function submitButton(label) {
  return el("button", { type: "submit", class: BUTTONS.primary }, label);
}

// The kit's eyebrow glyphs (ui-kit 0.42), in the order the heads of a view cycle through them.
// "" is the bare sl-eyebrow--mark; the others name the modifier worn with it. Six glyphs, so two
// neighbouring heads never share one. High contrast paints none of them and leaves no gap.
const MARK_GLYPHS = ["", "square", "tri", "circle", "half", "stair"];

function markedEyebrow(tag, text) {
  return el(tag, { class: "sl-eyebrow sl-eyebrow--mark" }, text);
}

// Gives every eyebrow under root its glyph by document position, so a head never repeats the one
// just before it. A view that re-renders (the routes poll) keeps each head's glyph only while its
// number of heads stays the same; a head added or removed shifts the glyphs of the ones after it.
function assignMarks(root) {
  root.querySelectorAll(".sl-eyebrow--mark").forEach((node, i) => {
    const glyph = MARK_GLYPHS[i % MARK_GLYPHS.length];
    for (const g of MARK_GLYPHS.slice(1)) node.classList.toggle("sl-eyebrow--mark-" + g, g === glyph);
  });
}

function card(eyebrow, title, ...children) {
  return el("section", { class: "sl-card" },
    eyebrow ? markedEyebrow("p", eyebrow) : [],
    el("h2", { class: "sl-card__title" }, title),
    el("div", { class: "sl-card__body stack" }, children));
}

function textInput(id, props) {
  return el("input", Object.assign({ type: "text", id: id, class: "sl-field__input" }, props));
}

function field(id, label, control, hint) {
  if (hint) control.setAttribute("aria-describedby", id + "-hint");
  const inner = control.tagName === "SELECT" ? el("span", { class: "sl-select" }, control) : control;
  return el("div", { class: "sl-field" },
    el("label", { class: "sl-field__label", for: id }, label),
    el("span", { class: FIELD_FX }, inner),
    hint ? el("p", { class: "sl-field__hint", id: id + "-hint" }, hint) : []);
}

function check(label, input) {
  input.classList.add("sl-check__input");
  return el("label", { class: "sl-check" }, input,
    el("span", { class: "sl-check__box" }), el("span", { class: "sl-check__label" }, label));
}

function badge(text, tone) {
  return el("span", { class: "sl-badge sl-badge--" + tone }, text);
}

// A kit bar for `value` of `max`. `valueText` is what assistive technology says instead of a
// percentage (aria-valuetext): the value as the page shows it, with its unit, where the bar maps a
// value that is not a share (a signed axis, a level in dBFS, frames of a total).
function progress(label, value, max, valueText) {
  const top = Math.max(max, 1);
  const shown = Math.min(value, top);
  return el("div", {
    class: "sl-progress", role: "progressbar", "aria-label": label,
    "aria-valuemin": 0, "aria-valuemax": top, "aria-valuenow": shown, "aria-valuetext": valueText,
    style: { "--sl-progress": Math.round((shown / top) * 100) + "%" },
  }, el("span", { class: "sl-progress__bar" }));
}

// The accessible name of a control repeated on each row: its visible text first (WCAG 2.5.3,
// label in name), then the row it acts on, so "Rename" on three rows is three different names.
function rowName(action, name) {
  return t("named_action", { action, name });
}

function empty(eyebrow, body) {
  return el("div", { class: "sl-empty" }, markedEyebrow("span", eyebrow), el("p", { class: "sl-empty__body" }, body));
}

// A kit table. A `null` head is an action column: its header is for assistive technology only.
function table(head, rows) {
  const th = (h) => el("th", {}, h === null ? el("span", { class: "sr-only" }, t("table_actions")) : h);
  return el("div", { class: "table-scroll" }, el("table", { class: "sl-table" },
    el("thead", {}, el("tr", {}, head.map(th))),
    el("tbody", {}, rows)));
}

// The kit's motion module (fx.js), or null: the caller then changes the page at once, as without it.
function motionKit() {
  return window.roboemotMotion || null;
}

// Opens or closes the `panel` of a disclosure `toggle` after a click. The kit finds the panel
// through aria-controls and hides it only once it has dissolved out.
function disclose(toggle, panel, open) {
  const kit = motionKit();
  if (kit) {
    if (open) kit.openDisclosure(toggle); else kit.closeDisclosure(toggle);
    return;
  }
  toggle.setAttribute("aria-expanded", String(open));
  panel.hidden = !open;
}

// A success toast leaves on its own after this long; an error stays until it is cleared, replaced or
// dismissed. The kit gives no duration: this leaves time to read a two-line message twice.
const NOTICE_SUCCESS_MS = 8000;
const toastState = { error: null, timer: null };
const SVG_NS = "http://www.w3.org/2000/svg";
const TOAST_ICONS = { success: "M3.5 8.5l3 3 6-7", danger: "M8 3.5v5M8 12v0.5", close: "M4 4l8 8M12 4l-8 8" };

// A 16-unit stroked glyph from TOAST_ICONS, hidden from assistive technology.
function toastIcon(name) {
  const svg = document.createElementNS(SVG_NS, "svg");
  const path = document.createElementNS(SVG_NS, "path");
  for (const [k, v] of [["viewBox", "0 0 16 16"], ["aria-hidden", "true"], ["focusable", "false"]]) svg.setAttribute(k, v);
  for (const [k, v] of [["d", TOAST_ICONS[name]], ["fill", "none"], ["stroke", "currentColor"], ["stroke-width", "2"], ["stroke-linecap", "round"], ["stroke-linejoin", "round"]]) path.setAttribute(k, v);
  svg.append(path);
  return svg;
}

// One toast at a time in the kit's toast stack (#notice, always in the page): a success in its
// polite region, an error in its alert region; "" clears. It always shows what it is given (an
// error equal to the last one is a new toast, announced again): a poll that keeps failing speaks
// once because it calls this only when it starts failing (pollFailed, live.js).
function notice(message, isError) {
  clearTimeout(toastState.timer);
  toastState.timer = null;
  toastState.error = isError && message ? message : null;
  for (const region of document.querySelectorAll("#notice .sl-toast-stack__live")) region.replaceChildren();
  if (!message) return;
  const tone = isError ? "danger" : "success";
  const toast = el("div", { class: "sl-toast sl-toast--" + tone },
    el("span", { class: "sl-toast__mark", "aria-hidden": "true" }, toastIcon(tone)),
    el("div", { class: "sl-toast__content" }, el("p", { class: "sl-toast__title" }, message)));
  let leaving = false;
  const dismiss = () => {
    if (leaving) return;
    leaving = true;
    clearTimeout(toastState.timer);
    const gone = () => toast.remove();
    const kit = motionKit();
    if (kit) kit.dissolveOut(toast, "toast").then(gone, gone);
    else gone();
  };
  toast.append(el("button", { type: "button", class: "sl-icon-btn sl-toast__dismiss", "aria-label": held("notice_dismiss"), onclick: dismiss },
    toastIcon("close")));
  document.getElementById(isError ? "notice-alert" : "notice-polite").append(toast);
  const kit = motionKit();
  if (kit) kit.dissolveIn(toast, "toast");
  // A toast the user is pointing at or has focused waits: removing it would drop the focus.
  const leave = () => {
    if (toast.matches(":focus-within, :hover")) toastState.timer = setTimeout(leave, NOTICE_SUCCESS_MS);
    else dismiss();
  };
  if (!isError) toastState.timer = setTimeout(leave, NOTICE_SUCCESS_MS);
}

// Clears the error `message` if it is still the one reported last: a poll that recovers takes back
// its own failure, never a newer message from something else.
function noticeWithdraw(message) {
  if (message && message === toastState.error) notice("");
}

// ---------------------------------------------------------------- api

// `fetch`, with the one failure that has no response named as such: it rejects with the code
// "unreachable" (network down, robot off, Wi-Fi lost), which `explain` words for the page.
async function request(path, init) {
  try {
    return await fetch(path, init);
  } catch (e) {
    throw new Error("unreachable");
  }
}

async function api(method, path, body, extra) {
  const headers = { ...extra };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (method !== "GET" && state.csrf) headers["X-CSRF-Token"] = state.csrf;
  const resp = await request(path, {
    method,
    headers,
    credentials: "same-origin",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let data = {};
  try { data = await resp.json(); } catch (e) { data = {}; }
  if (!resp.ok) {
    const err = new Error(data.error || "generic");
    err.status = resp.status;
    err.endpoint = data.endpoint;
    err.route = data.route; // the route a skill pack does not fit (Skills section)
    err.reason = data.reason; // why a skill file is not valid (Skills section)
    err.retryAfter = Number(resp.headers.get("Retry-After"));
    throw err;
  }
  return data;
}

// An error in the page language: `err.text` when the caller worded it for its context, else the
// string of its code, with the host, what was saved and the wait the server named.
function explain(err) {
  const known = err.text || state.strings["err_" + err.message];
  let text = known || t("err_generic");
  if (err.endpoint) text = text.replace("{host}", () => err.endpoint);
  if (err.route) text = text.replace("{route}", () => err.route);
  const why = err.reason && state.strings["skills_reason_" + err.reason];
  if (why) text += " " + why;
  if (err.saved) text += " " + err.saved;
  const wait = err.retryAfter;
  if (err.status === 429 && wait > 0 && wait <= 60) text += " " + t("dialog_retry_in", { n: wait });
  return text;
}

async function guarded(fn) {
  try {
    await fn();
  } catch (err) {
    if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
    notice(explain(err), true);
  }
}

// `guarded` for a call that draws a view. The view takes #view before its first await, so the token
// read right after the call starts is its own; an error of a view that was dropped since (a tab
// switch, a later view, logout) is not shown on the tab the user is on now. A view that failed
// before it drew anything says so in #view, where the user looks, and the alert region announces
// that text once without a toast that would repeat it; a view that drew keeps it and gets the toast.
async function guardedView(view) {
  let current = null;
  try {
    const pending = view();
    current = viewToken();
    await pending;
    if (current()) focusBack();
  } catch (err) {
    if (current && !current()) return;
    if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
    if (viewFailed(explain(err))) noticeSpoken(explain(err));
    else notice(explain(err), true);
  }
}

// The error `message` for assistive technology only: the alert region announces it once and
// nothing shows (the failed-view card already does). Clears any toast; "" from notice() clears it.
function noticeSpoken(message) {
  notice("");
  document.getElementById("notice-alert").append(el("p", { class: "sr-only" }, message));
}

// An empty #view after a failed load: a kit card with the error and a retry of the tab. A view
// that drew content keeps it (its polls handle their own failures). True when it drew the card.
function viewFailed(text) {
  const view = document.getElementById("view");
  if (view.hasChildNodes()) return false;
  const box = card(null, t("tab_" + state.tab), el("p", {}, text),
    el("div", { class: "row" }, button(held("retry"), "primary", () => showTab(state.tab))));
  box.id = "view-failed";
  view.append(box);
  return true;
}

// Runs `call` with `control` disabled and busy (aria-busy) and gives it back in a `finally`, so a
// second tap on slow Wi-Fi sends nothing; a control that is disabled already does not run it. The
// focus, lost when the control was disabled, comes back to it while it is still in the page.
async function whileBusy(control, call) {
  if (control.disabled) return undefined;
  control.disabled = true;
  control.setAttribute("aria-busy", "true");
  try {
    return await call();
  } finally {
    control.disabled = false;
    control.removeAttribute("aria-busy");
    const focus = document.activeElement;
    if (control.isConnected && (!focus || focus === document.body || focus === control)) control.focus();
  }
}

function stopPolling() {
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
  liveStopAudio(true);
  liveStopVideo(true);
  liveStopPrompts(true);
}

// ---------------------------------------------------------------- focus after a dialog

// The control that opened the last dialog, described so that its equal can be found once the
// caller's reload has drawn the view again: the row it sat in (`data-row`, `data-path`,
// `data-entry`), its names and the title of its card.
const focusReturn = { spot: null };
const FOCUSABLE = "button, input, select, textarea, a[href]";

// What `node` is, in terms that survive a redraw; null for a node outside #view.
function focusSpot(node) {
  if (!node || !document.getElementById("view").contains(node)) return null;
  const row = node.closest("[data-row], [data-path], [data-entry]");
  const attr = row ? ["data-row", "data-path", "data-entry"].find((a) => row.hasAttribute(a)) : null;
  const box = node.closest(".sl-card");
  const head = box && box.querySelector(".sl-card__title, h3");
  return {
    node, attr, key: attr ? row.getAttribute(attr) : null, tag: node.tagName,
    label: node.getAttribute("aria-label"), text: node.textContent.trim(),
    card: head ? head.textContent.trim() : null,
  };
}

const focusUsable = (node) => !node.disabled && !node.closest("[hidden]");

// The control equal to `spot` in the redrawn view (same row and tag; the same accessible name, else
// the same visible text: a rename changes the name "Rename: Mia", not the text "Rename"), else the
// heading of the card that held it: its own control (a group toggle), or the heading itself,
// focusable with tabindex -1 only until it loses the focus.
function focusTarget(spot) {
  const view = document.getElementById("view");
  const row = spot.attr ? [...view.querySelectorAll("[" + spot.attr + "]")].find((n) => n.getAttribute(spot.attr) === spot.key) : null;
  const usable = row ? [...row.querySelectorAll(FOCUSABLE)].filter((n) => n.tagName === spot.tag && focusUsable(n)) : [];
  const same = (spot.label && usable.find((n) => n.getAttribute("aria-label") === spot.label)) ||
    usable.find((n) => n.textContent.trim() === spot.text);
  if (same) return same;
  const head = spot.card && [...view.querySelectorAll(".sl-card")].map((c) => c.querySelector(".sl-card__title, h3"))
    .find((h) => h && h.textContent.trim() === spot.card && !h.closest("[hidden]"));
  if (!head) return null;
  const inner = head.querySelector(FOCUSABLE);
  if (inner && focusUsable(inner)) return inner;
  head.setAttribute("tabindex", "-1");
  head.addEventListener("blur", () => head.removeAttribute("tabindex"), { once: true });
  return head;
}

// Called once a view has drawn again: when the control that opened the last dialog left the page
// with the redraw (the focus fell to <body>), the focus goes to its equal. Used once.
function focusBack() {
  const spot = focusReturn.spot;
  focusReturn.spot = null;
  if (!spot || spot.node.isConnected) return;
  const focus = document.activeElement;
  if (focus && focus !== document.body) return;
  const target = focusTarget(spot);
  if (target) target.focus();
}

// ---------------------------------------------------------------- dialogs

// One modal for every confirmation, rename and PIN prompt. `run({pin, value})` is the API call; the
// dialog stays open with the error shown inline until it succeeds or is cancelled. The PIN lives in
// the input only: it is read once, passed to `run` and cleared. Resolves true on success, else null.
function ask(opts) {
  return new Promise((resolve) => {
    const dialog = el("dialog", { class: "sl-dialog", "aria-labelledby": "dialog-title" });
    const pin = opts.pin
      ? textInput("dialog-pin", { type: "password", autocomplete: "off", inputmode: "numeric", required: true, maxlength: "64" })
      : null;
    const value = opts.input
      ? textInput("dialog-value", { value: opts.input.value || "", maxlength: opts.input.max, required: true })
      : null;
    const failure = el("p", { class: "sl-field__error", id: "dialog-error", role: "alert", hidden: true });
    let closing = false; // dissolving out: Cancel, Confirm and Enter do nothing
    const leave = () => {
      if (closing) return;
      const kit = motionKit();
      if (!kit) { dialog.close(); return; }
      closing = true;
      kit.closeDialog(dialog).catch(() => dialog.close());
    };
    const cancel = button(t("dialog_cancel"), "plain", leave);
    const submit = el("button", { type: "submit", class: BUTTONS[opts.danger ? "danger" : "primary"] }, opts.confirm || t("dialog_confirm"));
    let done = null;
    let inflight = null;
    const mark = (input) => {
      for (const i of [pin, value]) if (i) { i.removeAttribute("aria-invalid"); i.removeAttribute("aria-describedby"); }
      if (input) { input.setAttribute("aria-invalid", "true"); input.setAttribute("aria-describedby", "dialog-error"); }
    };
    const form = el("form", {
      class: "dialog-form",
      onsubmit: async (ev) => {
        ev.preventDefault();
        if (closing) return;
        const args = { pin: pin ? pin.value : null, value: value ? value.value : null };
        if (pin) pin.value = "";
        failure.hidden = true;
        mark(null);
        submit.disabled = true;
        cancel.disabled = true;
        inflight = Promise.resolve(opts.run(args)).then(() => { done = true; });
        try {
          await inflight;
          leave();
        } catch (err) {
          if (err.status === 401 && err.message === "unauthorized") { dialog.close(); await boot(); return; }
          failure.textContent = explain(err);
          failure.hidden = false;
          const pinProblem = ["bad_pin", "locked", "busy", "pin_not_set"].includes(err.message);
          const target = (pinProblem || !value) ? pin : value;
          mark(target);
          if (target) target.focus();
        } finally {
          inflight = null;
          submit.disabled = false;
          cancel.disabled = false;
        }
      },
    },
    opts.message ? el("p", {}, opts.message) : [],
    opts.items ? el("ul", {}, opts.items.map((item) => el("li", {}, item))) : [],
    value ? field("dialog-value", opts.input.label, value) : [],
    pin ? field("dialog-pin", t("pin"), pin) : [],
    failure,
    el("div", { class: "sl-dialog__actions" }, cancel, submit));
    dialog.append(el("h2", { class: "sl-dialog__title", id: "dialog-title" }, opts.title), el("div", { class: "sl-dialog__body" }, form));
    // Esc and the Cancel button are refused while the request is pending: the outcome would be
    // lost. If the dialog closes anyway, the result still waits for the request to settle, so the
    // caller refreshes its view.
    // With the kit, Esc never closes natively: the dialog dissolves out first.
    dialog.addEventListener("cancel", (ev) => {
      const kit = motionKit();
      if (inflight || kit) ev.preventDefault();
      if (!inflight && kit) leave();
    });
    dialog.addEventListener("close", () => {
      if (pin) pin.value = "";
      dialog.remove();
      (inflight || Promise.resolve()).catch(() => {}).then(() => resolve(done));
    });
    focusReturn.spot = focusSpot(document.activeElement);
    document.body.append(dialog);
    const kit = motionKit();
    if (kit) kit.openDialog(dialog); // shows it in this task, then dissolves it in
    else dialog.showModal();
    (value || pin || cancel).focus(); // the first field, else Cancel: the safe choice of a confirm
  });
}

// ---------------------------------------------------------------- login and setup

// The login card is alone on its screen, so it carries the page's one art piece: a corner of
// quarter discs behind the title's far end. Decorative; high contrast paints nothing there.
function loginCard(body) {
  const box = card(null, t("login_title"), body);
  box.classList.add("sl-art-corner");
  return box;
}

function loginView() {
  newView();
  const view = document.getElementById("view");
  view.replaceChildren();
  if (!state.session.pin_set) {
    view.append(loginCard(el("p", {}, t("no_pin"))));
    return;
  }
  const pin = textInput("pin", { type: "password", autocomplete: "off", inputmode: "numeric" });
  const send = submitButton(t("login"));
  const form = el("form", {
    class: "stack",
    onsubmit: (ev) => {
      ev.preventDefault();
      whileBusy(send, () => guarded(async () => {
        const data = await api("POST", "/api/login", { pin: pin.value });
        pin.value = "";
        state.csrf = data.csrf;
        notice("");
        await boot();
        const tab = selectedTab(); // the login form is gone: the focus starts on the open tab
        if (tab) tab.focus();
      }));
    },
  }, field("pin", t("pin"), pin), el("div", { class: "row" }, send));
  view.append(loginCard(form));
  pin.focus();
}

// ---------------------------------------------------------------- enrollment

// The status poll runs while enrollment collects; a failed request is retried at the slow delay
// (LIVE_RETRY_MS, live.js) with the cards on screen marked as old, as on the Live tab.
function enrollmentView() {
  const current = newView();
  const view = document.getElementById("view");
  view.replaceChildren();
  const box = el("div", { class: "stack", id: "enroll-cards" });
  view.append(staleNote("enroll-stale", ["enroll-cards"]), box);
  const poll = async () => {
    if (!current()) return;
    stopPolling();
    try {
      const s = await api("GET", "/api/enrollment/status");
      if (!current()) return;
      await renderEnrollment(box, s, current);
      if (!current()) return;
      pollGood(box);
      if (["collecting", "ready"].includes(s.state)) {
        state.timer = setTimeout(poll, state.session.status_poll_ms || 1000);
      }
    } catch (err) {
      if (!current()) return;
      if (err.status === 401) { await boot(); return; }
      pollFailed(box, explain(err));
      state.timer = setTimeout(poll, LIVE_RETRY_MS);
    }
  };
  state.refresh = poll;
  poll();
}

async function renderEnrollment(box, s, current) {
  const stateKey = "state_" + s.state;
  const tone = { collecting: "info", ready: "success", completing: "info", completed: "success" }[s.state] || "warning";
  const parts = [
    el("p", {}, t("enroll_intro")),
    el("p", {}, t("state") + ": ", badge(state.strings[stateKey] || s.state, tone)),
  ];
  if (!["collecting", "ready", "completing"].includes(s.state)) {
    parts.push(el("div", { class: "row" }, button(t("enroll_start"), "primary",
      () => guarded(async () => { await api("POST", "/api/enrollment/start", {}); await state.refresh(); }))));
    box.replaceChildren(card(t("tab_enroll"), t("tab_enroll"), parts));
    return;
  }
  parts.push(
    el("p", {}, t("frames") + ": " + s.frames_collected + " / " + s.frames_needed),
    progress(t("frames"), s.frames_collected, s.frames_needed, s.frames_collected + " / " + s.frames_needed),
  );
  if (s.hints.length) {
    parts.push(el("ul", {}, s.hints.map((h) => el("li", {}, state.strings["hint_" + h] || h))));
  }
  parts.push(el("div", { class: "row" }, button(t("enroll_cancel"), "plain",
    () => guarded(async () => { await api("POST", "/api/enrollment/cancel", {}); await state.refresh(); }))));
  const cards = [busy(card(t("tab_enroll"), t("tab_enroll"), parts), s.state === "collecting")];
  if (s.can_complete) {
    if (!state.form) {
      const reg = await api("GET", "/api/registry");
      if (!current()) return;
      state.form = consentForm(reg.records.filter((r) => r.kind === "person" && r.status === "pending"));
    }
    cards.push(state.form);
  } else {
    state.form = null;
  }
  box.replaceChildren(...cards);
}

function consentForm(pendingPeople) {
  const max = String(state.session.name_max_chars || 64);
  const name = textInput("display_name", { maxlength: max, required: true });
  const who = textInput("consent_who", { maxlength: max, required: true });
  const scopes = ["face", "voice", "refresh"].map((s) =>
    check(t("scope_" + s), el("input", { type: "checkbox", value: s, checked: s !== "voice" })));
  const agreed = el("input", { type: "checkbox", id: "agreed" });
  const link = el("select", { id: "pending_id", class: "sl-field__input" },
    el("option", { value: "" }, t("pending_none")),
    pendingPeople.map((r) => el("option", { value: r.id }, r.display_name)));
  const send = submitButton(t("enroll_complete"));
  const form = el("form", {
    class: "stack",
    onsubmit: (ev) => {
      ev.preventDefault();
      whileBusy(send, () => guarded(async () => {
        await api("POST", "/api/enrollment/complete", {
          display_name: name.value,
          consent_who: who.value,
          scope: scopes.map((l) => l.firstChild).filter((c) => c.checked).map((c) => c.value),
          agreed: agreed.checked,
          pending_id: link.value || null,
        });
        notice(t("saved"));
        await state.refresh();
      }));
    },
  },
  el("div", { class: "sl-callout sl-callout--info" },
    el("div", { class: "sl-callout__body stack" }, el("p", {}, t("consent_biometric")), el("p", {}, t("consent_cloud")))),
  pendingPeople.length ? field("pending_id", t("pending_link"), link) : [],
  field("display_name", t("display_name"), name),
  field("consent_who", t("consent_who"), who),
  el("fieldset", { class: "stack" }, el("legend", { class: "sl-field__label" }, t("scope_title")), el("div", { class: "check-list" }, scopes)),
  check(t("agree"), agreed),
  el("div", { class: "row" }, send));
  return card(t("tab_enroll"), t("consent_title"), form);
}

// ---------------------------------------------------------------- registry

const STATUS_TONE = { pending: "warning", active: "success" };

async function registryView() {
  const current = newView();
  const view = document.getElementById("view");
  view.replaceChildren();
  const [list, quarantined] = await Promise.all([
    api("GET", "/api/registry"), api("GET", "/api/registry/quarantined"),
  ]);
  if (!current()) return;
  const rows = list.records;
  const entities = rows.filter((r) => r.kind !== "person");
  const body = rows.length === 0 ? empty(t("tab_registry"), t("registry_empty")) : table(
    [t("display_name"), t("table_kind_status"), t("last_seen"), null],
    rows.map((r) => el("tr", { "data-row": r.id },
      el("td", {}, r.display_name),
      el("td", {}, el("span", { class: "sl-tag sl-tag--plain" }, t("kind_" + r.kind)), " ",
        badge(state.strings["status_" + r.status] || r.status, STATUS_TONE[r.status] || "info")),
      el("td", {}, r.last_seen ? when(r.last_seen) : t("never")),
      el("td", { class: "actions" }, el("div", { class: "row" }, rowActions(r, entities))))));
  view.append(card(t("tab_registry"), t("registry_title"), body));
  view.append(card(t("tab_registry"), t("quarantined_title"),
    quarantined.keys.length === 0 ? empty(t("quarantined_title"), t("quarantined_none")) :
      el("ul", {}, quarantined.keys.map((k) => el("li", { "data-row": k }, k + " ", button(t("purge"), "danger", () => purgeKey(k), { small: true, attrs: { "aria-label": rowName(t("purge"), k) } }))))));
}

async function purgeKey(key) {
  const done = await ask({
    title: t("purge"), message: t("confirm_purge"), pin: true, danger: true, confirm: t("purge"),
    run: ({ pin }) => api("POST", "/api/registry/quarantined/purge", { key: key, confirm: true, pin: pin }),
  });
  if (done) await guardedView(registryView);
}

function rowActions(r, entities) {
  const reload = () => guardedView(registryView);
  const buttons = [button(t("rename"), "plain", async () => {
    const done = await ask({
      title: t("rename"), confirm: t("rename"),
      input: { label: t("new_name"), value: r.display_name, max: String(state.session.name_max_chars || 64) },
      run: ({ value }) => api("POST", "/api/registry/" + r.id + "/rename", { display_name: value }),
    });
    if (done) await reload();
  }, { small: true, attrs: { "aria-label": rowName(t("rename"), r.display_name) } })];
  if (r.kind === "person") {
    buttons.push(button(t("forget"), "danger", async () => {
      const done = await ask({
        title: t("forget"), message: t("confirm_forget", { name: r.display_name }), pin: true, danger: true, confirm: t("forget"),
        run: ({ pin }) => api("POST", "/api/registry/" + r.id + "/forget", { confirm: true, pin: pin }),
      });
      if (done) await reload();
    }, { small: true, attrs: { "aria-label": rowName(t("forget"), r.display_name) } }));
  } else {
    for (const other of entities.filter((o) => o.id !== r.id)) {
      buttons.push(button(t("merge") + " " + other.display_name, "plain", async () => {
        const done = await ask({
          title: t("merge"), message: t("confirm_merge", { drop: r.display_name, keep: other.display_name }),
          danger: true, confirm: t("merge"),
          run: () => api("POST", "/api/registry/merge", { keep_id: other.id, drop_id: r.id }),
        });
        if (done) await reload();
      }, { small: true, attrs: { "aria-label": rowName(t("merge") + " " + other.display_name, r.display_name) } }));
    }
    buttons.push(button(t("delete"), "danger", async () => {
      const done = await ask({
        title: t("delete"), message: t("confirm_delete", { name: r.display_name }), danger: true, confirm: t("delete"),
        run: () => api("POST", "/api/registry/" + r.id + "/delete", { confirm: true }),
      });
      if (done) await reload();
    }, { small: true, attrs: { "aria-label": rowName(t("delete"), r.display_name) } }));
  }
  return buttons;
}

// ---------------------------------------------------------------- catalogue, diagnostics

async function toBase64(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function importReport(report) {
  const created = report.items.filter((i) => i.created).length;
  const parts = [el("p", {}, t("catalogue_report", {
    created: tn("catalogue_created", created), existing: tn("catalogue_known", report.items.length - created),
  }))];
  if (report.photo !== "none") parts.push(el("p", { class: "hint" }, t("photo_" + report.photo)));
  if (report.truncated) parts.push(el("p", { class: "hint" }, t("catalogue_truncated")));
  if (report.conflicts.length) {
    parts.push(el("p", {}, t("catalogue_conflicts") + ":"),
      el("ul", {}, report.conflicts.map((c) => el("li", {}, c.name + ": " + (state.strings["conflict_" + c.code] || c.code)))));
  }
  return parts;
}

async function catalogueView() {
  const current = newView();
  const view = document.getElementById("view");
  view.replaceChildren();
  const data = await api("GET", "/api/catalogue");
  if (!current()) return;
  const xmp = el("input", { type: "file", id: "xmp_file", class: "sl-field__input", accept: ".xmp,application/rdf+xml,text/xml" });
  const photo = el("input", { type: "file", id: "photo_file", class: "sl-field__input", accept: "image/jpeg,image/png" });
  const result = el("div", { id: "import_result", role: "status" });
  const send = submitButton(t("catalogue_import"));
  const form = el("form", {
    class: "stack",
    onsubmit: (ev) => {
      ev.preventDefault();
      whileBusy(send, () => guarded(async () => {
        const file = xmp.files[0];
        if (!file) { notice(t("err_xmp_required"), true); return; }
        if (file.size > data.limits.max_xmp_bytes) { notice(t("err_xmp_too_large"), true); return; }
        const body = { xmp: await file.text() };
        if (photo.files[0]) {
          if (photo.files[0].size > data.limits.max_image_bytes) { notice(t("err_image_too_large"), true); return; }
          body.image_b64 = await toBase64(photo.files[0]);
        }
        const report = await api("POST", "/api/catalogue/import", body);
        notice("");
        await catalogueView();
        const shown = document.getElementById("import_result");
        if (shown) shown.replaceChildren(...importReport(report));
      }));
    },
  },
  field("xmp_file", t("catalogue_xmp"), xmp),
  field("photo_file", t("catalogue_photo"), photo),
  el("div", { class: "row" }, send));

  const confirmBy = (record, entryId) => guarded(async () => {
    await api("POST", "/api/catalogue/" + record.id + "/confirm", entryId ? { entry_id: entryId } : {});
    notice(t("saved"));
    await catalogueView();
  });
  const pending = data.records.filter((r) => r.status === "pending");
  const named = (action, name) => ({ small: true, attrs: { "aria-label": rowName(action, name) } });
  const origin = (r) => t("origin_" + r.origin) + ", " + (r.has_appearance ? t("has_appearance") : t("no_appearance"));
  const records = data.records.length === 0 ? empty(t("catalogue_pending"), t("catalogue_none")) : table(
    [t("display_name"), t("table_kind_origin"), null],
    data.records.map((r) => el("tr", { "data-row": r.id },
      el("td", {}, r.display_name),
      el("td", {}, el("span", { class: "sl-tag sl-tag--plain" }, t("kind_" + r.kind) + (r.category ? " (" + word("category_", r.category) + ")" : "")), " " + origin(r)),
      el("td", { class: "actions" }, el("div", { class: "row" },
        r.status === "pending" && r.has_appearance ?
          button(t("catalogue_activate"), "plain", () => confirmBy(r, null), named(t("catalogue_activate"), r.display_name)) : [],
        data.live.filter((e) => r.status === "pending" && e.kind === r.kind && (!r.category || e.category === r.category))
          // its visible text names the record already: that text is its whole name
          .map((e) => button(t("catalogue_confirm", { name: r.display_name }) + " ← " + word("category_", e.category) + " #" + e.entry_id.split("-").pop(),
            "plain", () => confirmBy(r, e.entry_id), { small: true })))))));
  const live = data.live.length === 0 ? empty(t("catalogue_live"), t("catalogue_live_none")) :
    el("ul", {}, data.live.map((e) => el("li", {}, t("kind_" + e.kind) + " " + word("category_", e.category) + " #" + e.entry_id.split("-").pop() +
      (e.identified ? " ✓" : ""))));
  const clearCandidates = () => ask({
    title: t("catalogue_clear"), message: t("catalogue_clear_confirm"), pin: true, danger: true, confirm: t("catalogue_clear"),
    run: async ({ pin }) => {
      const out = await api("POST", "/api/catalogue/candidates/clear", { confirm: true, pin: pin });
      notice(tn("catalogue_cleared", out.cleared));
    },
  });
  const clearTombstones = () => ask({
    title: t("tombstones_clear", { n: data.tombstones }), message: t("tombstones_clear_confirm"), pin: true, danger: true,
    confirm: t("tombstones_clear", { n: data.tombstones }),
    run: async ({ pin }) => {
      const out = await api("POST", "/api/catalogue/tombstones/clear", { confirm: true, pin: pin });
      notice(tn("tombstones_cleared", out.cleared));
    },
  });
  view.append(
    card(t("tab_catalogue"), t("tab_catalogue"), el("p", { class: "hint" }, t("catalogue_intro")), form, result),
    card(t("tab_catalogue"), t("catalogue_pending"), pending.length ? el("p", { class: "hint" }, t("catalogue_pick")) : [], records),
    card(t("tab_catalogue"), t("catalogue_live"), live),
    card(t("tab_catalogue"), t("catalogue_clear"), el("div", { class: "row" },
      button(t("catalogue_clear"), "danger", async () => { if (await clearCandidates()) await guardedView(catalogueView); }),
      data.tombstones ? button(t("tombstones_clear", { n: data.tombstones }), "plain",
        async () => { if (await clearTombstones()) await guardedView(catalogueView); }) : [])));
}

// ---------------------------------------------------------------- secrets (write-only)

// The key is typed once: it is read from the field and the field is emptied before the request is
// sent, and the PIN likewise, so a failure never leaves either in the page. The page never holds a
// stored value: the list has names and the routes that use them.
function secretsCard(data, reload) {
  const name = textInput("secret-name", { required: true, maxlength: String(data.max_name_chars), autocomplete: "off", autocapitalize: "off", spellcheck: "false" });
  const value = textInput("secret-value", {
    type: "password", required: true, autocomplete: "off", autocapitalize: "off", spellcheck: "false",
    maxlength: String(data.max_value_chars),
  });
  const pin = textInput("secret-pin", { type: "password", autocomplete: "off", inputmode: "numeric", required: true, maxlength: "64" });
  const send = submitButton(t("secret_save"));
  const form = el("form", {
    class: "stack", autocomplete: "off",
    onsubmit: (ev) => {
      ev.preventDefault();
      whileBusy(send, () => {
        const body = { name: name.value.trim(), value: value.value, pin: pin.value };
        value.value = "";
        pin.value = "";
        return guarded(async () => {
          try {
            await api("POST", "/api/secrets/set", body);
          } finally {
            body.value = "";
            body.pin = "";
          }
          name.value = "";
          notice(t("secret_saved", { name: body.name }));
          await reload();
        });
      });
    },
  },
  field("secret-name", t("secret_name"), name, t("secret_name_hint")),
  field("secret-value", t("secret_value"), value, t("secret_value_hint")),
  field("secret-pin", t("pin"), pin),
  el("div", { class: "row" }, send));
  const remove = (s) => guarded(async () => {
    const done = await ask({
      title: t("secret_remove_title", { name: s.name }), message: t("secret_remove_message"),
      pin: true, danger: true, confirm: t("secret_remove"),
      run: async ({ pin: entered }) => { await api("POST", "/api/secrets/remove", { name: s.name, pin: entered }); },
    });
    if (done) { notice(t("secret_removed", { name: s.name })); await reload(); }
  });
  // A secret in use cannot be removed: the reason is a visible line in its row, linked to the button.
  const rows = data.secrets.map((s, n) => {
    const hintId = s.used_by.length ? "secret-in-use-" + n : null;
    return el("tr", { "data-row": s.name },
      el("td", {}, s.name),
      el("td", {}, badge(t(s.set ? "secret_set" : "secret_unset"), s.set ? "success" : "warning")),
      el("td", {}, s.used_by.length ? t("secret_used_by", { routes: s.used_by.join(", ") }) : t("secret_unused")),
      el("td", {}, el("div", { class: "stack" }, button(t("secret_remove"), "danger", () => remove(s), {
        small: true, attrs: { disabled: s.used_by.length > 0, "aria-label": rowName(t("secret_remove"), s.name), "aria-describedby": hintId },
      }), hintId ? el("p", { class: "hint", id: hintId }, t("secret_in_use_hint")) : [])));
  });
  return card(t("tab_routes"), t("secrets_title"), el("p", { class: "hint" }, t("secrets_intro")),
    rows.length ? table([t("secret_name"), t("table_secret_status"), t("table_secret_used_by"), null], rows) : el("p", { class: "hint" }, t("secrets_none")),
    form);
}

// ---------------------------------------------------------------- route form (add and edit)

const ROUTE_LOCALITIES = ["auto", "local", "cloud"];
const ROUTE_KINDS = ["chat", "realtime"]; // chosen when a route is added; shown read-only after
const ROUTE_PROTOCOLS = ["openai_realtime", "gemini_live"]; // likewise; a realtime route's wire
const ROUTE_PROTOCOL_DEFAULT = "openai_realtime";
const ROUTE_KEY_LITERAL = "@literal"; // not a valid secret name: a key written in the config file

// One form for a new route (`route` null) and for an existing one. A key is chosen from the stored
// names, never typed. `save(values, form)` runs the PIN dialog and the calls. A new route's form
// offers `presets` (GET /api/routes `presets`) as buttons that fill it in.
function routeForm(route, secrets, nameMax, save, presets = []) {
  const id = (k) => "route-" + (route ? route.name : "new") + "-" + k;
  const name = route ? null : textInput(id("name"), { required: true, maxlength: String(nameMax), autocomplete: "off", spellcheck: "false" });
  const url = textInput(id("url"), { type: "url", required: !route, autocomplete: "off", spellcheck: "false", placeholder: t(route ? "route_url_keep" : "route_url_placeholder") });
  const model = textInput(id("model"), { required: true, autocomplete: "off", spellcheck: "false", value: route ? route.model : "" });
  const locality = el("select", { id: id("locality"), class: "sl-field__input" },
    ROUTE_LOCALITIES.map((l) => el("option", { value: l }, t("route_locality_" + l))));
  locality.value = route ? route.locality : "cloud";
  const kind = route ? null : el("select", { id: id("kind"), class: "sl-field__input" },
    ROUTE_KINDS.map((k) => el("option", { value: k }, t("route_kind_" + k))));
  if (kind) kind.value = "chat";
  const protocol = route ? null : el("select", { id: id("protocol"), class: "sl-field__input" },
    ROUTE_PROTOCOLS.map((p) => el("option", { value: p }, t("route_protocol_" + p))));
  if (protocol) protocol.value = ROUTE_PROTOCOL_DEFAULT;
  const voice = textInput(id("voice"), { autocomplete: "off", spellcheck: "false", list: id("voices"), value: route ? route.voice || "" : "" });
  const voices = voiceList(id("voices"), route ? route.protocol : protocol.value);
  if (protocol) protocol.addEventListener("change", () => fillVoices(voices, protocol.value));
  const range = state.routeTimeout || {};
  const timeout = textInput(id("timeout"), {
    type: "number", step: "any", inputmode: "decimal", autocomplete: "off",
    ...(range.min !== undefined ? { min: String(range.min) } : {}), ...(range.max !== undefined ? { max: String(range.max) } : {}),
    value: route && route.connect_timeout_s != null ? String(route.connect_timeout_s) : "",
  });
  // protocol and voice apply to a realtime route only: shown for that kind alone; a stored route
  // can preview the voice typed or picked
  const isRealtime = () => (route ? route.kind : kind.value) === "realtime";
  const realtimeOnly = [
    protocol ? field(id("protocol"), t("route_protocol"), protocol, t("route_protocol_hint")) : null,
    el("div", { class: "stack" }, field(id("voice"), t("route_voice"), voice, t("route_voice_hint")), voices,
      route ? voicePreview(route.name, () => voice.value.trim(), id("voice")) : []),
    field(id("timeout"), t("route_timeout"), timeout, t("route_timeout_hint")),
  ].filter(Boolean);
  const showRealtime = () => { for (const f of realtimeOnly) f.hidden = !isRealtime(); };
  if (kind) kind.addEventListener("change", showRealtime);
  const current = !route || route.key === "none" ? "" : (route.key === "secret" ? route.secret.name : ROUTE_KEY_LITERAL);
  const names = secrets.filter((s) => s.set).map((s) => s.name);
  const keys = [["", t("route_key_none")]];
  if (current === ROUTE_KEY_LITERAL) keys.push([ROUTE_KEY_LITERAL, t("route_key_literal")]);
  else if (current && !names.includes(current)) keys.push([current, current + " (" + t("secret_unset") + ")"]);
  for (const n of names) keys.push([n, n]);
  const key = el("select", { id: id("key"), class: "sl-field__input" }, keys.map(([v, label]) => el("option", { value: v }, label)));
  key.value = current;
  // A preset sets every field it fills and resets the others to the form's defaults, so a second
  // preset never keeps a field of the first. Its key is chosen when stored; else the API keys card
  // gets its name and the form says to store it first. The choice survives a redraw of the tab.
  const keyHint = el("p", { class: "hint", id: id("preset-key"), role: "status" });
  const applyPreset = (p) => {
    const f = p.fields;
    name.value = f.name || "";
    kind.value = f.kind || "chat";
    protocol.value = f.protocol || ROUTE_PROTOCOL_DEFAULT;
    fillVoices(voices, protocol.value);
    url.value = f.base_url || "";
    model.value = f.model || "";
    locality.value = f.locality || "cloud";
    timeout.value = f.connect_timeout_s != null ? String(f.connect_timeout_s) : "";
    voice.value = "";
    const stored = names.includes(p.secret);
    key.value = stored ? p.secret : "";
    keyHint.textContent = stored ? "" : t("route_preset_key_missing", { name: p.secret });
    fillSecretName(p, secrets);
    state.routePreset = p.id;
    showRealtime();
  };
  // a name typed by hand is the owner's route, not the preset's: a redraw no longer refills it
  if (name) name.addEventListener("input", () => { state.routePreset = null; });
  const presetRow = route || !presets.length ? [] : el("div", { class: "stack" },
    markedEyebrow("p", t("route_presets")),
    el("p", { class: "hint" }, t("route_presets_hint")),
    el("div", { class: "row" }, presets.map((p) => button(p.label, "plain", () => applyPreset(p),
      { small: true, attrs: { "data-preset": p.id, "aria-describedby": id("preset-key") } }))),
    keyHint);
  const send = submitButton(t(route ? "route_save" : "route_add"));
  const form = el("form", {
    class: "stack", autocomplete: "off",
    onsubmit: (ev) => {
      ev.preventDefault();
      const rt = isRealtime();
      // text the number field cannot read is refused, never sent as "empty" (the shared value)
      if (rt && timeout.validity && timeout.validity.badInput) { notice(t("route_timeout_invalid"), true); return; }
      const typed = timeout.value.trim();
      const kept = route && route.connect_timeout_s != null ? route.connect_timeout_s : null;
      whileBusy(send, () => guarded(() => save({
        name: name ? name.value.trim() : route.name, base_url: url.value.trim(), model: model.value.trim(),
        locality: locality.value, key: key.value, voice: rt ? voice.value.trim() : (route ? route.voice || "" : ""),
        connect_timeout_s: rt ? (typed === "" ? null : Number(typed)) : kept,
        ...(kind ? { kind: kind.value } : {}), ...(protocol && rt ? { protocol: protocol.value } : {}),
      })));
    },
  },
  presetRow,
  name ? field(id("name"), t("route_name"), name) : [],
  field(id("url"), t("route_url"), url, route ? t("route_url_hint_edit") : null),
  field(id("model"), t("route_model"), model),
  field(id("locality"), t("route_locality"), locality, t("route_locality_hint")),
  kind ? field(id("kind"), t("route_kind"), kind, t("route_kind_hint")) : [],
  realtimeOnly,
  field(id("key"), t("route_key"), key, t("route_key_hint")),
  el("div", { class: "row" }, send));
  showRealtime();
  const chosen = route ? null : presets.find((p) => p.id === state.routePreset);
  if (chosen) applyPreset(chosen);
  return form;
}

// The API keys card's name field gets a preset's secret name while that secret is not stored,
// so the owner only types the key. Nothing happens when the card is not in the page (yet).
function fillSecretName(preset, secrets) {
  const field = document.getElementById("secret-name");
  const stored = secrets.some((s) => s.set && s.name === preset.secret);
  if (field && !stored) field.value = preset.secret;
}

// The voices known for a route protocol (GET /api/routes `voices`), as the datalist of a voice
// input: a picker that still takes any typed name.
function voiceList(id, protocol) {
  return fillVoices(el("datalist", { id }), protocol);
}

function fillVoices(list, protocol) {
  const names = (state.routeVoices || {})[protocol || ROUTE_PROTOCOL_DEFAULT] || [];
  list.replaceChildren(...names.map((n) => el("option", { value: n })));
  return list;
}

// A play button for the voice `voiceOf()` names on route `name`, with its status line: busy while
// the preview runs, a worded code when it fails. Nothing plays until the button is pressed.
function voicePreview(name, voiceOf, idBase) {
  const status = el("p", { class: "hint", id: idBase + "-preview", role: "status" });
  const play = button(t("voice_preview_play"), "plain", () => whileBusy(play, () => playVoicePreview(name, voiceOf(), status)),
    { small: true, attrs: { "aria-label": rowName(t("voice_preview_play"), name), "aria-describedby": status.id } });
  return el("div", { class: "stack" }, el("div", { class: "row" }, play), status);
}

// One preview (POST /api/routes/voice_preview): the WAV is decoded and played with Web Audio (the
// page's CSP has no media source for a blob URL). A failure is worded from its code only.
async function playVoicePreview(name, voice, status) {
  status.textContent = t("voice_preview_busy");
  try {
    const resp = await request("/api/routes/voice_preview", {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(state.csrf ? { "X-CSRF-Token": state.csrf } : {}) },
      body: JSON.stringify({ route: name, voice }),
    });
    if (!resp.ok) {
      let data = {};
      try { data = await resp.json(); } catch (e) { data = {}; }
      if (resp.status === 401 && data.error === "unauthorized") { await boot(); return; }
      status.textContent = previewError(data, resp);
      return;
    }
    const buffer = await resp.arrayBuffer();
    try {
      await playWav(buffer);
    } catch (err) {
      status.textContent = t("voice_preview_err_decode");
      return;
    }
    status.textContent = t("voice_preview_played", { voice: voice || t("voice_preview_default") });
  } catch (err) {
    status.textContent = explain(err);
  }
}

// What a failed preview says: its code worded (a 1008 close as a refusal that can be transient),
// else the API's error code as every call words it (with the wait a 429 names).
function previewError(data, resp) {
  if (data.error !== "preview_failed") {
    const err = new Error(data.error || "generic");
    err.status = resp.status;
    err.retryAfter = Number(resp.headers.get("Retry-After"));
    return explain(err);
  }
  if (data.close_code === 1008) return t("voice_preview_err_1008");
  return state.strings["voice_preview_err_" + data.code] || t("voice_preview_failed", { code: data.code });
}

// One AudioContext for the page, made on the first play (a user gesture); a new preview stops the
// one still playing.
const voicePlayer = { ctx: null, source: null };

async function playWav(buffer) {
  if (!voicePlayer.ctx) voicePlayer.ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (voicePlayer.ctx.state === "suspended") await voicePlayer.ctx.resume();
  const decoded = await voicePlayer.ctx.decodeAudioData(buffer);
  if (voicePlayer.source) {
    try { voicePlayer.source.stop(); } catch (e) { /* already ended (InvalidStateError) */ }
  }
  voicePlayer.source = voicePlayer.ctx.createBufferSource();
  voicePlayer.source.buffer = decoded;
  voicePlayer.source.connect(voicePlayer.ctx.destination);
  voicePlayer.source.start();
}

// A key sent over http to a host that is not this machine crosses the network unencrypted.
function insecureHost(origin) {
  const m = /^http:[/][/](\[[^\]]*\]|[^:/]*)/.exec(origin);
  return Boolean(m) && !(m[1] === "localhost" || m[1] === "[::1]" || /^127\./.test(m[1]));
}

// Calls for a new route or for the changed fields of an existing one, behind one PIN dialog. A route
// with a key sends it to the host of its URL: the dialog names that host and the call carries it as
// the acknowledgement (the server names the one it expects when it differs).
// An edit is several calls (R3 SF4), ordered so a key never reaches a host the owner did not mean:
// a locality change to cloud first (stricter; a local route refuses a new URL), then a key that
// changes is unbound when it goes away or the route moves, then the URL moves (with no key bound,
// no acknowledgement), then the new key is bound to the new host, then the rest. The
// first failure stops the rest; the error names what was already saved, and a retry resumes there.
async function saveRoute(route, v) {
  let ack = null;
  const origin = routeOrigin(v.base_url || (route && route.base_url) || "");
  const keyed = v.key !== "" && v.key !== ROUTE_KEY_LITERAL;
  const current = !route || route.key === "none" ? "" : (route.key === "secret" ? route.secret.name : ROUTE_KEY_LITERAL);
  const keyChanged = route && v.key !== current;
  const urlChanged = route && v.base_url && v.base_url !== (route.base_url || "");
  const moved = urlChanged && routeOrigin(v.base_url) !== routeOrigin(route.base_url || "");
  const unbind = keyChanged && current !== "" && (!keyed || moved);
  const target = origin || ack;
  const steps = []; // [label, call(pin)]
  const mapAck = async (call) => {
    try {
      return await call();
    } catch (err) {
      if (err.message === "endpoint_ack_required" && err.endpoint) {
        ack = err.endpoint;
        const text = document.querySelector("dialog .sl-dialog__body p");
        if (text) text.textContent = ackMessage(ack);
      }
      throw err;
    }
  };
  const bindKey = (secret) => (pin) => mapAck(() => api("POST", "/api/routes/key", {
    name: route.name, secret, pin,
    ...(secret !== null && (ack || origin) ? { ack_endpoint: ack || origin } : {}),
  }));
  if (!route) {
    steps.push([v.name, (pin) => mapAck(() => api("POST", "/api/routes/add", {
      name: v.name, base_url: v.base_url, model: v.model, locality: v.locality, kind: v.kind || "chat",
      ...(v.protocol && v.protocol !== ROUTE_PROTOCOL_DEFAULT ? { protocol: v.protocol } : {}),
      ...(v.voice ? { voice: v.voice } : {}),
      ...(v.connect_timeout_s != null ? { connect_timeout_s: v.connect_timeout_s } : {}),
      secret: keyed ? v.key : null, pin,
      ...(keyed && (ack || origin) ? { ack_endpoint: ack || origin } : {}),
    }))]);
  } else {
    const keyAtMove = current !== "" && !unbind; // the key still bound when the URL moves
    const path = (f) => "llm_routes." + route.name + "." + f;
    const set = (f, value) => (pin) => mapAck(() => api("POST", "/api/settings", { path: path(f), value, pin,
      ...(f === "base_url" && keyAtMove && (ack || routeOrigin(value)) ? { ack_endpoint: ack || routeOrigin(value) } : {}) }));
    // To cloud is stricter and goes first: a local route refuses a new URL while it is local.
    const toCloud = v.locality !== route.locality && v.locality === "cloud";
    if (toCloud) steps.push([t("route_locality"), set("locality", v.locality)]);
    if (unbind) steps.push([t("route_key"), bindKey(null)]);
    if (urlChanged) steps.push([t("route_url"), set("base_url", v.base_url)]);
    if (keyChanged && keyed) steps.push([t("route_key"), bindKey(v.key)]);
    if (v.locality !== route.locality && !toCloud) steps.push([t("route_locality"), set("locality", v.locality)]);
    if (v.model !== route.model) steps.push([t("route_model"), set("model", v.model)]);
    if (v.voice !== (route.voice || "")) steps.push([t("route_voice"), set("voice", v.voice)]);
    const keptTimeout = route.connect_timeout_s != null ? route.connect_timeout_s : null;
    if (v.connect_timeout_s !== keptTimeout) steps.push([t("route_timeout"), set("connect_timeout_s", v.connect_timeout_s)]);
    if (!steps.length) { notice(t("settings_unchanged")); return; }
  }
  const sends = keyed || (moved && current !== "" && !keyChanged);
  const realtime = (route ? route.kind : v.kind) === "realtime";
  const direct = (route ? route.protocol : v.protocol) === "gemini_live"; // direct mode only: no provider hosts
  const extraHosts = realtime && !direct ? (state.realtimeKeyHosts || []) : [];
  const ackMessage = (host) => t("route_key_message", { host }) + (insecureHost(host) ? " " + t("route_key_insecure") : "") +
    (extraHosts.length ? " " + t("route_key_hosts", { hosts: extraHosts.join(", ") }) : "");
  const message = sends && target ? ackMessage(target) : (route ? route.name : v.name);
  let next = 0; // steps before this index are saved: a retry of the dialog resumes here
  let notApplied = false;
  let ran = false;
  await pinnedCall(message, t(route ? "route_save" : "route_add"), async (pin) => {
    for (; next < steps.length; next++) {
      try {
        const result = await steps[next][1](pin);
        if (result && result.applied === false) notApplied = true;
      } catch (err) {
        if (route && next > 0) {
          const saved = [...new Set(steps.slice(0, next).map(([label]) => label))].join(", ");
          err.saved = t("route_partial", { items: saved });
        }
        throw err;
      }
    }
    ran = true;
    return {};
  });
  if (ran) {
    if (!route) state.routePreset = null;
    const done = t(route ? "route_saved" : "route_added", { name: route ? route.name : v.name });
    notice(notApplied ? done + " " + t("settings_not_applied") : done, notApplied);
  }
  await routesView();
}

const REALTIME_FACTS = [
  "protocol", "mode", "allocator_host", "connect_host", "header_to_connect_host",
  "platform_id_sent", "update_seen", "setup_ms", "first_audio_ms", "item_delete",
  "tools_sent", "charged", "usage_reported", "failure", "close_code",
  "server_error_code", "server_error_about",
];

const REALTIME_WORDS = {
  protocol: "route_protocol_", mode: "rt_mode_", header_to_connect_host: "rt_header_", item_delete: "rt_item_",
  failure: "live_code_", close_code: "rt_close_",
};

// Facts shown only where they apply: the allocator in platform mode, a Gemini setup's tools and
// its late token totals on a gemini_live route; a report from before a fact has none of it.
const REALTIME_SHOWN = {
  allocator_host: (r) => r.mode === "platform",
  tools_sent: (r) => r.protocol === "gemini_live",
  usage_reported: (r) => r.protocol === "gemini_live",
};

// What the Routes tab shows of the running session of the active realtime route (SPEC 8, 12A).
const SESSION_FACTS = [
  "state", "reason", "idle_closes", "go_aways", "usage_reports", "items_delete_emulated",
  "wire_session", "wire_total",
];

// One fact of the running session: a state or reason worded, codec counts as "name n", or a count.
function sessionFact(name, value) {
  if (name === "state" || name === "reason") return value === null || value === undefined ? t("live_none") : word("live_code_", value);
  if (value && typeof value === "object") {
    const counts = Object.entries(value);
    return counts.length ? counts.map(([k, n]) => k + " " + n).join(", ") : t("live_none");
  }
  return realtimeFact(name, value);
}

// One fact of a realtime check: yes / no, a worded code, or a host or server code as it is.
function realtimeFact(name, value) {
  if (value === null || value === undefined) return t("live_none");
  if (typeof value === "boolean") return t(value ? "live_yes" : "live_no");
  return REALTIME_WORDS[name] ? word(REALTIME_WORDS[name], value) : String(value);
}

// A check's reason in the page language from its `code` and `params`. A report kept from before
// the codes has none: only its status shows (its English reason is not). `why` and `reasoned`
// add a clause.
function checkReason(c) {
  if (!c.code) return "";
  const p = Object.assign({}, c.params);
  if (p.failure !== undefined) p.failure = word("live_code_", p.failure);
  const parts = [t("check_reason_" + c.code, p)];
  if (p.why) parts.push(t("check_why_" + p.why, { detail: p.detail || "" }));
  if (p.withheld) parts.push(t("check_withheld"));
  if (p.reasoned) parts.push(tn("check_reasoned", p.reasoned));
  return parts.join("; ");
}

// The "Sees images" switch of a chat route (SPEC 8, Surroundings snapshots): turning it on asks
// for the PIN after saying what leaves the robot; turning it off takes the PIN too. A cancelled
// dialog puts the switch back. Several routes may have it on: their priority (owner decisions
// 2026-11-25) is shown as "Priority n of m" with "Move up" / "Move down" (`imagesOrder`); a
// route that refuses (429, 400, 415, unusable) is skipped until the next day. The state line
// shows codes only (`images_state`, `images_reason`). `order` holds `ranked` (the image routes'
// names by priority), `stored` (the saved order) and `chat` (every chat route's name).
function imagesSwitch(r, order) {
  const id = "route-" + r.name + "-images";
  const box = el("input", { type: "checkbox", id, role: "switch" });
  box.checked = !!r.images;
  box.addEventListener("change", () => guarded(async () => {
    const on = box.checked;
    const changes = [{ path: "llm_routes." + r.name + ".images", value: on }];
    const result = await pinnedCall(t(on ? "route_images_on_message" : "route_images_off_message", { name: r.name }),
      t(on ? "route_images_on" : "route_images_off"),
      (pin) => api("POST", "/api/settings/batch", { changes, pin }), null, t("route_images_title", { name: r.name }));
    if (!result) { box.checked = !on; return; }
    await routesView();
  }));
  const state = r.images
    ? [el("p", { class: "hint", id: id + "-state" }, t("route_images_state_" + r.images_state) + (r.images_reason ? " (" + r.images_reason + ")" : "")),
      ...(r.images_count > 1 ? [el("p", { class: "hint", id: id + "-rank" }, t("route_images_rank", { n: r.images_rank, total: r.images_count })),
        imagesOrder(r, order.ranked, order.stored, order.chat)] : [])]
    : [];
  return [el("p", {}, el("label", { for: id }, box, " " + t("route_images"))), ...state];
}

// The order to store after a move: the stored order (`stored`) keeps every chat route's name
// in its place (an image route switched off keeps its slot for when it is on again), a name of
// no chat route (`chat`) is dropped, the image routes not listed yet are appended, and the image
// routes' slots take their new order (`moved`).
function mergedImageOrder(stored, moved, chat) {
  const full = stored.filter((n) => chat.includes(n));
  for (const n of moved) if (!full.includes(n)) full.push(n);
  const next = moved.slice();
  return full.map((n) => (moved.includes(n) ? next.shift() : n));
}

// "Move up" / "Move down" of an image route: swaps it with its neighbour in `ranked` (the image
// routes' names by priority) and saves the merged order (`mergedImageOrder`) as
// `surroundings.image_route_order` behind the PIN. Only the order changes, so no privacy approval
// is asked. Up is disabled on the first, down on the last.
function imagesOrder(r, ranked, stored, chat) {
  const at = ranked.indexOf(r.name);
  const move = (step) => guarded(async () => {
    const order = ranked.slice();
    [order[at], order[at + step]] = [order[at + step], order[at]];
    const where = { name: r.name, n: at + step + 1, total: order.length };
    const changes = [{ path: "surroundings.image_route_order", value: mergedImageOrder(stored, order, chat) }];
    const result = await pinnedCall(t("route_images_order_message", where), t("route_images_order_confirm"),
      (pin) => api("POST", "/api/settings/batch", { changes, pin }), null, t("route_images_order_title", { name: r.name }));
    if (!result) return;
    notice(t("route_images_moved", where));
    await routesView();
  });
  const id = "route-" + r.name + "-images-";
  return el("div", { class: "row" },
    button(t("route_images_up"), "plain", () => move(-1), { attrs: { id: id + "up", disabled: at <= 0, "aria-label": rowName(t("route_images_up"), r.name) } }),
    button(t("route_images_down"), "plain", () => move(1), { attrs: { id: id + "down", disabled: at < 0 || at >= ranked.length - 1, "aria-label": rowName(t("route_images_down"), r.name) } }));
}

async function routesView() {
  const current = newView();
  const view = document.getElementById("view");
  const before = document.getElementById("routes-cards"); // the cards a failed poll marked as old
  const data = await api("GET", "/api/routes");
  if (!current()) return;
  state.realtimeKeyHosts = data.realtime_key_hosts || [];
  state.routeVoices = data.voices || {};
  state.routeTimeout = data.connect_timeout_s || {};
  const presets = data.presets || [];
  if (!presets.some((p) => p.id === state.routePreset)) state.routePreset = null;
  let secrets = null;
  let secretsError = null;
  try {
    secrets = await api("GET", "/api/secrets");
  } catch (err) {
    secretsError = err;
  }
  if (!current()) return;
  if (secretsError) {
    if (secretsError.message === "secret_store") notice(explain(secretsError), true);
    else if (secretsError.message !== "secrets_unavailable") throw secretsError;
  }
  const secretList = secrets ? secrets.secrets : [];
  view.replaceChildren();
  const verdict = (c) => el("li", {}, t("check_" + c.name) + ": ", badge(t("status_" + c.status), c.status === "pass" ? "success" : (c.status === "fail" ? "danger" : "info")), " " + checkReason(c));
  // A realtime check names hosts and outcome codes only (SPEC 8, 12): codes are worded, hosts
  // and the server's own error codes are shown as they come.
  const realtimeFacts = (report) => report.kind !== "realtime" ? [] :
    [el("ul", {}, REALTIME_FACTS.filter((f) => f in report && (!REALTIME_SHOWN[f] || REALTIME_SHOWN[f](report)))
      .map((f) => el("li", {}, t("rt_" + f) + ": " + realtimeFact(f, report[f]))))];
  const sessionFacts = (s) => !s ? [] : [markedEyebrow("p", t("route_session")),
    el("ul", {}, SESSION_FACTS.map((f) => el("li", {}, t("rt_s_" + f) + ": " + sessionFact(f, s[f]))))];
  const show = (box, report) => {
    const head = report.error ? t("route_error_" + report.error) : t(report.ok ? "route_ok" : "route_failed");
    box.replaceChildren(
      el("p", {}, head + " " + t("route_at", { at: when(report.checked_at) })),
      el("ul", {}, report.checks.map(verdict)),
      ...realtimeFacts(report));
  };
  const order = {
    ranked: data.routes.filter((r) => r.images).sort((a, b) => a.images_rank - b.images_rank).map((r) => r.name),
    stored: data.image_route_order || [],
    chat: data.routes.filter((r) => r.kind !== "realtime").map((r) => r.name),
  };
  const cards = data.routes.map((r) => {
    const box = el("div", { role: "status" });
    if (r.running) box.append(el("p", { class: "hint" }, t("route_running")));
    else if (r.last_check) show(box, r.last_check);
    else box.append(el("p", { class: "hint" }, t("route_never")));
    const run = button(t("route_check"), "plain", () => whileBusy(run, () => guarded(async () => {
      await api("POST", "/api/routes/" + encodeURIComponent(r.name) + "/check", {});
      await routesView();
    })), { attrs: { disabled: r.running, "aria-label": rowName(t("route_check"), r.name) } });
    const editId = "route-" + r.name + "-edit";
    const edit = el("div", { id: editId, hidden: true }, routeForm(r, secretList, data.name_max_chars, (v) => saveRoute(r, v)));
    // a disclosure: aria-expanded is the state (the form stays shown while it dissolves out)
    const toggle = button(t("route_edit"), "plain", () => {
      disclose(toggle, edit, toggle.getAttribute("aria-expanded") !== "true");
    }, { attrs: { "aria-label": rowName(t("route_edit"), r.name), "aria-expanded": "false", "aria-controls": editId } });
    const remove = button(t("route_remove"), "danger", () => guarded(async () => {
      const done = await ask({
        title: t("route_remove_title", { name: r.name }), message: t("route_remove_message"), pin: true, danger: true,
        confirm: t("route_remove"),
        run: async ({ pin }) => { await api("POST", "/api/routes/remove", { name: r.name, pin }); },
      });
      if (done) { notice(t("route_removed", { name: r.name })); await routesView(); }
    }), { attrs: { "aria-label": rowName(t("route_remove"), r.name) } });
    const routeCard = busy(card(t("tab_routes"), r.name,
      el("p", { class: "hint" }, r.model + " @ " + r.endpoint + ", " + t("route_locality_" + r.locality) + ", " + t("route_kind_" + (r.kind || "chat")) +
        (r.protocol && r.protocol !== ROUTE_PROTOCOL_DEFAULT ? ", " + t("route_protocol_" + r.protocol) : "")),
      r.secret ? el("p", { class: "hint" }, t(r.secret.set ? "route_secret_set" : "route_secret_missing", { name: r.secret.name })) :
        (r.key === "literal" ? el("p", { class: "hint" }, t("route_key_literal")) : []),
      r.kind === "realtime" ? [] : imagesSwitch(r, order),
      el("div", { class: "row" }, run, toggle, r.removable ? remove : []), box, sessionFacts(r.session), edit), r.running);
    routeCard.dataset.row = r.name;
    return routeCard;
  });
  const addCard = card(t("tab_routes"), t("route_add_title"), el("p", { class: "hint" }, t("route_add_intro")),
    routeForm(null, secretList, data.name_max_chars, (v) => saveRoute(null, v), presets));
  // Names kept as typed (admin PIN, one request): shown here only until the view is redrawn.
  const refusedBox = el("div", { role: "status" });
  const showRefused = async () => {
    let out = null;
    const done = await ask({
      title: t("refused_title"), message: t("refused_hint"), pin: true, confirm: t("refused_show"),
      run: async ({ pin }) => { out = await api("POST", "/api/pseudonyms/refused", { pin: pin }); },
    });
    if (!done || !out) return;
    refusedBox.replaceChildren(!out.enabled ? el("p", { class: "hint" }, t("refused_off")) :
      (out.names.length ? el("ul", {}, out.names.map((n) => el("li", {}, n))) : el("p", { class: "hint" }, t("refused_none"))));
  };
  const grid = el("div", { class: "view-grid", id: "routes-cards" },
    card(t("tab_routes"), t("tab_routes"), el("p", { class: "hint" }, t("routes_intro"))),
    ...(cards.length ? cards : [empty(t("tab_routes"), t("routes_none"))]),
    addCard,
    ...(secrets ? [secretsCard(secrets, routesView)] : []),
    card(t("tab_routes"), t("refused_title"), el("p", { class: "hint" }, t("refused_hint")),
      el("div", { class: "row" }, button(t("refused_show"), "plain", () => guarded(showRefused))), refusedBox));
  view.append(staleNote("routes-stale", ["routes-cards"]), grid);
  const kept = presets.find((p) => p.id === state.routePreset);
  if (kept) fillSecretName(kept, secretList); // the API keys card is in the page only now
  if (before) pollRecovered(before);
  pollGood(grid);
  focusBack();
  if (data.routes.some((r) => r.running)) {
    clearTimeout(state.timer);
    state.timer = setTimeout(refreshRoutes, ROUTES_POLL_MS);
  }
}

// The poll redraws the page; it waits while a form field has the focus so typing is not lost. A
// failed request keeps the cards, marks them as old and is retried at the slow delay (LIVE_RETRY_MS).
async function refreshRoutes() {
  if (state.tab !== "routes") return;
  const focus = document.activeElement;
  const typing = focus && document.getElementById("view").contains(focus) && ["INPUT", "SELECT", "TEXTAREA"].includes(focus.tagName);
  let delay = ROUTES_POLL_MS;
  if (!typing) {
    const grid = document.getElementById("routes-cards");
    let current = null;
    try {
      const pending = routesView();
      current = viewToken();
      await pending;
      return;
    } catch (err) {
      if ((current && !current()) || state.tab !== "routes") return;
      if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
      if (grid && grid.isConnected) pollFailed(grid, explain(err));
      else notice(explain(err), true);
      delay = LIVE_RETRY_MS;
    }
  }
  clearTimeout(state.timer);
  state.timer = setTimeout(refreshRoutes, delay);
}

async function debugView() {
  const current = newView();
  const view = document.getElementById("view");
  view.replaceChildren();
  const report = await api("GET", "/api/debug");
  if (!current()) return;
  const sections = report.sections || {};
  const robotOnly = Object.fromEntries(Object.entries(sections).filter(([, s]) => s && s.scope === "robot"));
  const coreOnly = Object.fromEntries(Object.entries(sections).filter(([, s]) => !(s && s.scope === "robot")));
  const block = (cmd, data) => el("article", { class: "sl-term-block" },
    el("header", { class: "sl-term-block__head" },
      el("span", { class: "sl-term-block__cmd" }, el("span", { class: "sl-term-block__prompt" }, "$"), " " + cmd)),
    el("pre", { class: "sl-term-block__out pre-scroll" }, JSON.stringify(data, null, 2)));
  const hasRobot = Object.keys(robotOnly).length > 0;
  view.append(card(t("tab_debug"), t("debug_title"),
    el("div", { class: "row" }, button(t("debug_refresh"), "plain", () => guardedView(debugView))),
    markedEyebrow("h3", t("settings_core")),
    block("GET /api/debug", hasRobot ? { ...report, sections: coreOnly } : report),
    hasRobot ? [markedEyebrow("h3", t("settings_robot")), block("GET /api/debug (robot)", robotOnly)] : []));
}

// ---------------------------------------------------------------- shell

const TABS = {
  enroll: enrollmentView,
  registry: registryView,
  catalogue: catalogueView,
  routes: routesView,
  settings: settingsView,
  live: liveView,
  emotions: emotionsView,
  tools: toolsView,
  debug: debugView,
};

// While a tab waits for its first answer: #view is busy (aria-busy, what assistive technology
// reads) and a muted line says so on screen. The line is busy too: the kit's thinking matrix
// (mounted by fx.js) shows while it is. The matrix is a span put before the text's own span.
function viewLoading(on) {
  const line = document.getElementById("view-loading");
  if (line.hidden === !on) return;
  line.lastElementChild.textContent = on ? t("loading") : "";
  line.hidden = !on;
  for (const busyEl of [line, document.getElementById("view")]) {
    if (on) busyEl.setAttribute("aria-busy", "true");
    else busyEl.removeAttribute("aria-busy");
  }
}

// The tab's view starts on an empty #view. A view that draws before its first await shows no
// loading line; the others show it until they put something in #view (the observer below) or
// settle, unless a later view took #view meanwhile. Resolves once the view settled.
function showTab(name) {
  stopPolling();
  newView();
  state.tab = name;
  const view = document.getElementById("view");
  view.setAttribute("aria-labelledby", "tab-" + name);
  view.replaceChildren();
  notice("");
  pollForget();
  focusReturn.spot = null;
  for (const b of tabButtons()) {
    const on = b.dataset.tab === name;
    b.setAttribute("aria-selected", String(on));
    b.classList.toggle("sl-fx-aurora", on);
    b.classList.toggle("sl-fx-aurora--linear", on);
  }
  const tab = selectedTab();
  tabRove(tab);
  // On a narrow screen the strip scrolls sideways: the open tab stays in sight.
  if (tab && tab.scrollIntoView) tab.scrollIntoView({ inline: "nearest", block: "nearest" });
  history.replaceState(null, "", "#" + name);
  document.title = t("tab_" + name) + " · " + t("title");
  const done = guardedView(TABS[name]);
  const current = viewToken();
  viewLoading(!view.hasChildNodes());
  done.then(() => { if (current()) viewLoading(false); });
  return done;
}

const DEFAULT_TAB = "enroll";
const tabButtons = () => [...document.querySelectorAll("#tabs [role=tab]")];
const selectedTab = () => document.querySelector('#tabs [aria-selected="true"]');

// The tab a fragment names ("#live"), or null for one that names none.
function tabOf(hash) {
  const name = String(hash || "").replace(/^#/, "");
  return Object.hasOwn(TABS, name) ? name : null;
}

// Roving tabindex: `target` is the one tab the Tab key reaches.
function tabRove(target) {
  for (const b of tabButtons()) b.tabIndex = b === target ? 0 : -1;
}

// Manual activation (WAI-ARIA tabs pattern): arrows, Home and End move the focus only, so moving
// across Live does not start its polls on the robot. A click opens the focused tab; Enter and
// Space click it, as on any button.
function tabKeys(ev) {
  const tabs = tabButtons();
  const at = tabs.indexOf(document.activeElement);
  const from = at >= 0 ? at : tabs.indexOf(selectedTab());
  const to = { ArrowRight: from + 1, ArrowLeft: from - 1, Home: 0, End: tabs.length - 1 }[ev.key];
  if (to === undefined) return;
  ev.preventDefault();
  const next = tabs[(to + tabs.length) % tabs.length];
  tabRove(next);
  next.focus();
}

// Focus that leaves the strip puts its tab stop back on the open tab, where Tab enters it again.
function tabLeave(ev) {
  if (!ev.currentTarget.contains(ev.relatedTarget)) tabRove(selectedTab());
}
document.getElementById("tabs").addEventListener("focusout", tabLeave);

// A bookmark or a fragment typed by hand opens its tab; nothing while logged out.
window.addEventListener("hashchange", () => {
  const name = tabOf(location.hash);
  if (state.csrf === null || document.getElementById("tabs").hidden || !name || name === state.tab) return;
  showTab(name);
});

function themeControl() {
  const box = document.getElementById("theme");
  const theme = window.roboemotTheme;
  if (!theme) { box.hidden = true; return; }
  box.setAttribute("aria-label", t("theme"));
  const paint = () => {
    for (const b of box.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.mode === theme.mode()));
  };
  const pick = (mode, item) => {
    theme.set(mode);
    const kit = motionKit();
    if (kit) kit.selectSegment(item); else paint();
  };
  box.replaceChildren(...theme.modes.map((mode) =>
    el("button", { type: "button", class: "sl-segmented__item", "data-mode": mode, onclick: (ev) => pick(mode, ev.currentTarget) },
      t("theme_" + mode.replace("-", "_")))));
  paint();
}

function shell() {
  const tabs = document.getElementById("tabs");
  tabs.hidden = false;
  tabs.onkeydown = tabKeys;
  tabs.setAttribute("aria-label", t("tabs_label"));
  const asked = location.hash.replace(/^#/, "");
  if (asked) state.tab = tabOf(asked) || DEFAULT_TAB;
  tabs.replaceChildren(...Object.keys(TABS).map((name) =>
    el("button", { type: "button", role: "tab", id: "tab-" + name, "aria-controls": "view", class: "sl-tabs__tab", "data-tab": name, onclick: () => showTab(name) }, t("tab_" + name))));
  const out = document.getElementById("logout");
  out.hidden = false;
  out.textContent = t("logout");
  out.onclick = () => guarded(async () => {
    resetSettingsState();
    await api("POST", "/api/logout", {});
    state.csrf = null;
    await boot();
  });
  liveBannerStart();
  return showTab(state.tab);
}

// Takes the page strings of GET /api/strings: the text, the `lang` of the document, the title and
// the theme control, which is drawn outside the views.
function applyStrings(strings) {
  state.strings = strings.strings;
  state.lang = strings.language;
  document.documentElement.lang = strings.language;
  document.title = t("title");
  document.getElementById("title").textContent = t("title");
  themeControl();
}

// The page language changed (a saved `conversation.language`): loads its strings and redraws the
// shell on the current tab, so no text stays in the old language. Resolves once the tab has drawn.
async function relanguage() {
  applyStrings(await api("GET", "/api/strings"));
  return shell();
}

async function boot() {
  stopPolling();
  liveBannerStop();
  const [strings, session] = await Promise.all([api("GET", "/api/strings"), api("GET", "/api/session")]);
  state.session = session;
  applyStrings(strings);
  if (session.authenticated) {
    state.csrf = session.csrf;
    shell();
  } else {
    state.csrf = null;
    resetSettingsState();
    document.getElementById("tabs").hidden = true;
    document.getElementById("logout").hidden = true;
    loginView();
  }
}

// Views render asynchronously and in parts, so the glyphs follow the DOM rather than the code
// that builds it. Mutation callbacks run before the next paint: a head never shows the wrong one.
const viewRoot = document.getElementById("view");
new MutationObserver(() => assignMarks(viewRoot)).observe(viewRoot, { childList: true, subtree: true });
new MutationObserver(() => { if (viewRoot.hasChildNodes()) viewLoading(false); }).observe(viewRoot, { childList: true });

// The kit header is sticky and wraps on a narrow screen, so its height is measured, not assumed:
// published as --app-header-h on the root, it keeps what the page scrolls to (scroll-padding-top)
// and the sticky settings nav below the header (style.css). Without ResizeObserver, window
// resizes stand in for the header's own.
function headerWatch() {
  const header = document.querySelector(".sl-header");
  const publish = () => document.documentElement.style.setProperty("--app-header-h", Math.ceil(header.getBoundingClientRect().height) + "px");
  publish();
  if (typeof ResizeObserver === "function") new ResizeObserver(publish).observe(header);
  else window.addEventListener("resize", publish);
}
headerWatch();

// Loads the page; a failure says the robot is out of reach and offers to try again.
function start() {
  boot().catch(bootFailed);
}

// The strings may be missing here: the text comes from PAGE_HELD.
function bootFailed() {
  notice(held("err_unreachable"), true);
  const view = document.getElementById("view");
  view.replaceChildren(el("div", { class: "row" }, button(held("retry"), "primary", () => {
    view.replaceChildren();
    notice("");
    start();
  }, { attrs: { id: "boot-retry" } })));
}

start();
