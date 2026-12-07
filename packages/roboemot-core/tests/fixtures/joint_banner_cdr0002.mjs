// CDR-0002: every tab shows one banner with the `joint_warning` of GET /api/live/viewers, and
// hides it once the poll no longer carries one. Run by joint_fault_webui_cdr0002_test.py.
import assert from "node:assert/strict";
import { test } from "node:test";
import { loadPage, settle } from "../webui_js/harness.mjs";

const POLL_MS = 15;
const WARNING = "Right antenna is not responding. Turn the robot off, free the antenna, then turn the robot on.";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

test("the joint warning banner is on every tab and goes away after recovery", async (t) => {
  let faulty = false;
  const page = await loadPage({
    "GET /api/session": { authenticated: true, csrf: "tok", pin_set: true, status_poll_ms: 60000 },
    "GET /api/strings": { language: "en", strings: {} },
    "GET /api/enrollment/status": { state: "idle", frames_collected: 0, frames_needed: 0, hints: [] },
    "GET /api/live/viewers": () => ({
      video_viewers_active: false, count: 0, poll_ms: POLL_MS,
      ...(faulty ? { joint_warning: WARNING } : {}),
    }),
  });
  t.after(() => page.window.close());
  const { document } = page;
  const banner = document.getElementById("joint-fault-banner");
  const shown = () => document.body.textContent.split(WARNING).length - 1;
  await sleep(POLL_MS * 6);
  assert.equal(banner.hidden, true);
  assert.ok(banner.classList.contains("sl-callout"));

  faulty = true;
  await sleep(POLL_MS * 6);
  const names = [...document.querySelectorAll("#tabs [role=tab]")].map((b) => b.dataset.tab);
  assert.ok(names.length > 1);
  for (const name of names) {
    document.querySelector(`#tabs [data-tab="${name}"]`).click();
    await settle();
    await sleep(POLL_MS * 3);
    assert.equal(banner.hidden, false, name);
    assert.equal(banner.textContent.trim(), WARNING, name);
    assert.equal(shown(), 1, name);
  }

  faulty = false;
  await sleep(POLL_MS * 6);
  assert.equal(banner.hidden, true);
});
