// CDR-0004 scenarios, one per process: `node scenarios.mjs <name>`. Driven by
// tests/test_webui_motion_cdr0004.py.
import assert from "node:assert/strict";
import { listenerErrors } from "./dom.mjs";
import { loadPage, motionStub, settle, sleep, stubbedPage } from "./harness.mjs";

// ---------------------------------------------------------------- dialog

// `ask()` with a `run` that counts its calls and waits for `succeed()` or `fail(err)`.
function openAsk(page) {
  const out = { runs: 0, done: false, result: undefined };
  let settleRun;
  const run = () => {
    out.runs += 1;
    return new Promise((resolve, reject) => { settleRun = { resolve, reject }; });
  };
  page.window.ask({ title: "T", run }).then((result) => { out.done = true; out.result = result; });
  const dialog = page.document.querySelector("dialog");
  const form = dialog.querySelector("form");
  const confirm = form.querySelector('button[type="submit"]');
  const cancel = form.querySelector('button[type="button"]');
  // Enter in a form presses its default button: nothing happens while that button is disabled.
  const enter = () => confirm.click();
  const succeed = async () => { settleRun.resolve(); await settle(); };
  const fail = async (err) => { settleRun.reject(err); await settle(); };
  return Object.assign(out, { dialog, confirm, cancel, enter, succeed, fail });
}

const escape = (page, dialog) => {
  const ev = new page.window.Event("cancel", { cancelable: true });
  dialog.dispatchEvent(ev);
  return ev;
};

async function dialogResultAfterDissolve() {
  const page = await stubbedPage();
  const ok = openAsk(page);
  assert.equal(page.motion.of("openDialog").length, 1, "opened through openDialog");
  assert.equal(page.motion.of("openDialog")[0].node, ok.dialog);
  assert.ok(ok.dialog.open);
  ok.confirm.click();
  await ok.succeed();
  assert.equal(page.motion.of("closeDialog").length, 1);
  assert.equal(page.motion.of("closeDialog")[0].node, ok.dialog);
  assert.ok(ok.dialog.open, "still open while it dissolves out");
  assert.equal(ok.done, false, "no result before the dissolve ends");
  await page.motion.finish();
  assert.equal(ok.done, true);
  assert.equal(ok.result, true);
  assert.equal(ok.dialog.isConnected, false);

  const no = openAsk(page);
  no.cancel.click();
  await settle();
  assert.equal(page.motion.of("closeDialog").length, 2, "Cancel closes through closeDialog");
  assert.equal(no.done, false);
  await page.motion.finish();
  assert.equal(no.done, true);
  assert.equal(no.result, null);
  assert.equal(no.dialog.isConnected, false);
}

async function dialogRunsOnce() {
  const page = await stubbedPage();
  const one = openAsk(page);
  one.confirm.click();
  one.confirm.click();
  one.enter();
  await settle();
  assert.equal(one.runs, 1, "one run while the request is pending");
  await one.succeed();
  assert.equal(page.motion.of("closeDialog").length, 1);
  one.confirm.click();
  one.enter();
  one.cancel.click();
  await settle();
  assert.equal(one.runs, 1, "no second run while the dialog dissolves out");
  assert.equal(page.motion.of("closeDialog").length, 1, "Cancel does nothing during the dissolve");
  assert.ok(one.dialog.open);
  assert.equal(one.done, false);
  await page.motion.finish();
  assert.equal(one.result, true);

  const two = openAsk(page);
  two.cancel.click();
  two.confirm.click();
  two.enter();
  two.cancel.click();
  await settle();
  assert.equal(two.runs, 0, "Confirm and Enter do nothing once the dialog is closing");
  assert.equal(page.motion.of("closeDialog").length, 2);
  await page.motion.finish();
  assert.equal(two.result, null);
}

async function dialogEscape() {
  const page = await stubbedPage();
  const idle = openAsk(page);
  const first = escape(page, idle.dialog);
  assert.equal(first.defaultPrevented, true, "an idle cancel event is default-prevented");
  assert.equal(page.motion.of("closeDialog").length, 1);
  await page.motion.finish();
  assert.equal(idle.done, true);
  assert.equal(idle.result, null);

  const busy = openAsk(page);
  busy.confirm.click();
  const second = escape(page, busy.dialog);
  assert.equal(second.defaultPrevented, true, "a pending cancel event is default-prevented");
  assert.equal(page.motion.of("closeDialog").length, 1, "not closed while the request is pending");
  assert.ok(busy.dialog.open);
}

async function dialogUnauthorized() {
  const page = await stubbedPage();
  const lost = openAsk(page);
  assert.equal(page.motion.of("openDialog").length, 1);
  lost.confirm.click();
  await lost.fail(Object.assign(new Error("unauthorized"), { status: 401 }));
  assert.equal(lost.dialog.open, false, "closed without waiting for a dissolve");
  assert.equal(lost.dialog.isConnected, false);
  assert.equal(lost.done, true);
  assert.equal(lost.result, null);
}

// ---------------------------------------------------------------- toast

const toasts = (page) => page.document.querySelectorAll("#notice .sl-toast");

async function toastDissolves() {
  const page = await stubbedPage();
  const timers = [];
  page.window.setTimeout = (fn, ms) => { timers.push({ fn, ms }); return 0; };

  page.window.notice("Bad key.", true);
  const [error] = toasts(page);
  let [came] = page.motion.of("dissolveIn");
  assert.ok(came, "a new toast dissolves in");
  assert.equal(came.node, error);
  assert.equal(came.kind, "toast");
  assert.equal(came.parentId, "notice-alert", "already in its live region");
  error.querySelector(".sl-toast__dismiss").click();
  await settle();
  const [leaving] = page.motion.of("dissolveOut");
  assert.ok(leaving, "dismiss dissolves out");
  assert.equal(leaving.node, error);
  assert.equal(leaving.kind, "toast");
  assert.ok(error.isConnected, "in the page until the dissolve ends");
  await page.motion.finish();
  assert.equal(error.isConnected, false);

  page.window.notice("Saved.");
  const [success] = toasts(page);
  came = page.motion.of("dissolveIn")[1];
  assert.equal(came.node, success);
  assert.equal(came.parentId, "notice-polite");
  assert.equal(timers.length, 1);
  timers[0].fn();
  await settle();
  assert.equal(page.motion.of("dissolveOut")[1].node, success, "the timeout dissolves out");
  assert.equal(page.motion.of("dissolveOut")[1].kind, "toast");
  assert.ok(success.isConnected);
  await page.motion.finish();
  assert.equal(success.isConnected, false);
}

async function toastReplacedAtOnce() {
  const page = await stubbedPage();
  page.window.notice("A", true);
  const [a] = toasts(page);
  page.window.notice("B", true);
  const [b] = toasts(page);
  assert.equal(toasts(page).length, 1, "a new message removes the old toast at once");
  assert.equal(a.isConnected, false);
  assert.equal(page.motion.of("dissolveIn").length, 2);

  b.querySelector(".sl-toast__dismiss").click();
  page.window.notice("C", true);
  const [c] = toasts(page);
  assert.equal(toasts(page).length, 1, "a toast that is dissolving out goes at once too");
  assert.equal(b.isConnected, false);
  await page.motion.finish();
  assert.ok(c.isConnected, "the end of an old dissolve leaves the new toast");

  page.window.notice("");
  assert.equal(toasts(page).length, 0, "clear removes at once");
}

// ---------------------------------------------------------------- folds

// Each builds one fold and returns its toggle.
const FOLDS = {
  async nested(page) {
    page.run('{ const d = nestedDisclosure("k", "T", () => [el("p", {}, "inside")]); document.body.append(d.toggle, d.body); }');
    return page.document.querySelector("button.sl-disclosure");
  },
  async toolsAdvanced(page) {
    page.run('document.body.append(toolsFold("tools-advanced-x", [el("p", {}, "row")]))');
    return page.document.querySelector('button[aria-controls="tools-advanced-x"]');
  },
  async toolsCatalogue(page) {
    page.run('toolsState.catalogue = { groups: [{ id: "pop", stations: [] }] }; document.body.append(toolsCatalogue())');
    return page.document.getElementById("tools-catalogue-toggle");
  },
  async livePrompts(page) {
    page.run('{ const box = el("div"); document.body.append(box); livePromptsBuild(box); }');
    return page.document.getElementById("live-prompts-toggle");
  },
  async routeEdit(page) {
    await page.run("routesView()");
    await settle();
    return page.document.querySelector('button[aria-controls="route-cloud-edit"]');
  },
};

const ROUTES = {
  "GET /api/routes": {
    routes: [{ name: "cloud", model: "m", endpoint: "h", locality: "cloud", kind: "chat", key: "none", removable: false, running: false }],
    name_max_chars: 32,
  },
  "GET /api/secrets": { secrets: [], max_name_chars: 32, max_value_chars: 64 },
};

async function foldClicks(name) {
  const page = await stubbedPage({ routes: ROUTES });
  const toggle = await FOLDS[name](page);
  const panel = page.document.getElementById(toggle.getAttribute("aria-controls"));
  const names = () => page.motion.calls.filter((c) => c.name.endsWith("Disclosure")).map((c) => c.name);
  assert.equal(panel.hidden, true);
  assert.deepEqual(names(), []);

  toggle.click();
  await settle();
  assert.deepEqual(names(), ["openDisclosure"]);
  const [opened] = page.motion.of("openDisclosure");
  assert.equal(opened.node, toggle);
  assert.ok(opened.panelChildren > 0, "the body is filled before the open dissolve");
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(panel.hidden, false);

  toggle.click();
  await settle();
  assert.deepEqual(names(), ["openDisclosure", "closeDisclosure"]);
  assert.equal(page.motion.of("closeDisclosure")[0].node, toggle);

  // the out dissolve has not ended: aria-expanded, not `hidden`, says the fold is closed
  toggle.click();
  await settle();
  assert.deepEqual(names(), ["openDisclosure", "closeDisclosure", "openDisclosure"]);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
}

const dissolves = (motion) => motion.calls.filter((c) => /^(dissolve|openDisclosure|closeDisclosure)/.test(c.name));

async function foldRestored(name) {
  const page = await stubbedPage();
  const first = await FOLDS[name](page);
  first.click();
  await settle();
  assert.equal(page.motion.of("openDisclosure").length, 1);
  const before = dissolves(page.motion).length;
  page.document.body.querySelectorAll("button.sl-disclosure").forEach((node) => node.remove());
  const oldPanel = page.document.getElementById(first.getAttribute("aria-controls"));
  oldPanel.remove();

  const again = await FOLDS[name](page);
  await settle();
  const panel = page.document.getElementById(again.getAttribute("aria-controls"));
  assert.notEqual(again, first);
  assert.equal(again.getAttribute("aria-expanded"), "true");
  assert.equal(panel.hidden, false, "restored open, visible at once");
  assert.ok(panel.childNodes.length > 0);
  assert.equal(dissolves(page.motion).length, before, "no dissolve while a view draws");
}

// ---------------------------------------------------------------- settings groups

function field(path, extra = {}) {
  return {
    path, kind: "text", nullable: false, value: "a", default: "a", source: "schema", ge: null, le: null, unit: null,
    restart: false, admin_only: false, opt_in: false, conservative: null, advanced: false, description: "", choices: null,
    item_kind: null, length: null, key: null, entry: null, secret: false, private: false, writable: true, removable: null, ...extra,
  };
}

async function settingsFolds() {
  const page = await stubbedPage({
    routes: { "GET /api/settings": { fields: [field("voice.label", { value: "b" }), field("voice.extra", { advanced: true })], pin_required: true } },
  });
  await page.run("settingsView()");
  await settle();
  const byId = (id) => page.document.getElementById(id);
  const click = async (id) => { byId(id).click(); await settle(); };
  const count = () => dissolves(page.motion).length;
  assert.equal(count(), 0, "drawing the view dissolves nothing");

  await click("grp-core-voice");
  assert.equal(count(), 1, "a click that opens a group dissolves its body in");
  let call = dissolves(page.motion)[0];
  assert.equal(call.name, "dissolveIn");
  assert.equal(call.kind, "disclosure");
  assert.equal(call.node, byId("grp-core-voice-body"));
  assert.equal(call.hidden, false, "after the redraw");
  assert.ok(call.children > 0, "after the redraw");

  await click("adv-core-voice-toggle");
  assert.equal(count(), 2, "a click that opens an advanced fold dissolves its body in");
  call = dissolves(page.motion)[1];
  assert.equal(call.name, "dissolveIn");
  assert.equal(call.kind, "disclosure");
  assert.equal(call.node, byId("adv-core-voice"), "the body of the redrawn fold");
  assert.equal(call.connected, true);
  assert.equal(call.hidden, false);
  assert.ok(call.children > 0);

  await click("adv-core-voice-toggle");
  assert.equal(byId("adv-core-voice").hidden, true);
  await click("grp-core-voice");
  assert.equal(byId("grp-core-voice-body").hidden, true);
  assert.equal(count(), 2, "closing dissolves nothing");

  const search = byId("settings-search");
  search.value = "voice";
  search.dispatchEvent(new page.window.Event("input"));
  await sleep(300);
  assert.equal(byId("grp-core-voice-body").hidden, false, "the search opens the group");
  assert.equal(count(), 2, "searching dissolves nothing");

  search.value = "";
  search.dispatchEvent(new page.window.Event("input"));
  await sleep(300);
  await click("settings-changed");
  assert.equal(byId("grp-core-voice-body").hidden, false, "the filter opens the group");
  assert.equal(count(), 2, "filtering dissolves nothing");
}

// ---------------------------------------------------------------- theme

async function themeSwitch() {
  const page = await stubbedPage();
  const button = (mode) => page.document.querySelector(`#theme button[data-mode="${mode}"]`);
  assert.equal(page.motion.of("selectSegment").length, 0, "the first draw does not call it");
  assert.equal(button("auto").getAttribute("aria-pressed"), "true", "the first draw paints");
  button("dark").click();
  assert.equal(page.window.roboemotTheme.mode(), "dark");
  assert.equal(page.motion.of("selectSegment").length, 1);
  assert.equal(page.motion.of("selectSegment")[0].node, button("dark"));
}

// ---------------------------------------------------------------- without the module, then with it

async function lateModule(absent) {
  const page = await loadPage({ before: (window) => { window.roboemotMotion = absent === "null" ? null : undefined; } });

  // no module: everything happens in the same task, as today
  const plain = openAsk(page);
  assert.ok(plain.dialog.open);
  plain.cancel.click();
  assert.equal(plain.dialog.isConnected, false);
  await settle();
  assert.equal(plain.result, null);

  const idle = openAsk(page);
  const pressed = escape(page, idle.dialog);
  assert.ok(!(pressed.defaultPrevented && idle.dialog.open), "Escape closes an idle dialog");
  if (!pressed.defaultPrevented) idle.dialog.close(); // the browser's own action
  await settle();
  assert.equal(idle.result, null);

  page.window.notice("Saved.");
  toasts(page)[0].querySelector(".sl-toast__dismiss").click();
  assert.equal(toasts(page).length, 0);

  const fold = await FOLDS.toolsAdvanced(page);
  const panel = page.document.getElementById("tools-advanced-x");
  fold.click();
  assert.equal(panel.hidden, false);
  fold.click();
  assert.equal(panel.hidden, true);

  const theme = (mode) => page.document.querySelector(`#theme button[data-mode="${mode}"]`);
  theme("light").click();
  assert.equal(theme("light").getAttribute("aria-pressed"), "true");
  assert.equal(theme("auto").getAttribute("aria-pressed"), "false");

  // the module loads after the page: the controls use it from then on
  const motion = motionStub(page.window);
  page.window.roboemotMotion = motion.module;
  openAsk(page);
  assert.equal(motion.of("openDialog").length, 1);
  page.window.notice("Saved.");
  assert.equal(motion.of("dissolveIn").length, 1);
  fold.click();
  assert.equal(motion.of("openDisclosure").length, 1);
  theme("dark").click();
  assert.equal(motion.of("selectSegment").length, 1);
}

const SCENARIOS = {
  dialogResultAfterDissolve, dialogRunsOnce, dialogEscape, dialogUnauthorized,
  toastDissolves, toastReplacedAtOnce, foldClicks, foldRestored, settingsFolds, themeSwitch, lateModule,
};

const [name, argument] = process.argv.slice(2);
await SCENARIOS[name](argument);
assert.deepEqual(listenerErrors.map((e) => String(e.stack || e)), []);
process.exit(0); // page timers would keep node alive
