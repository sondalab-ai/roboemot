"use strict";
// Live tab (SPEC 11A, 12): the robot's inner state, polled from GET /api/live/state, plus the audio
// cards (two level meters and the opt-in transcript), polled from GET /api/live/audio at their own
// rate. Levels and text only: no sound, no media. Shares the helpers of app.js (el, t, api,
// card, badge, progress, empty, notice, explain, stopPolling, boot, state), so this file loads first
// and only calls them at run time. Text goes through textContent and styles through the CSSOM.
//
// Video card: polls GET /api/live/frame.jpg at the rate the state names (`video.poll_ms`), only
// while the tab is open and visible and the card is not paused. Each JPEG becomes an object URL on
// the <img>; the previous URL is revoked at once, and every URL is revoked when polling stops.
// Banner: while logged in, every page polls GET /api/live/viewers and shows the kit callout
// #live-video-banner while someone is watching the video (any tab, any browser). The same poll
// carries `joint_warning` while a joint does not respond: #joint-fault-banner shows it.
//
// "What's happening" (#live-activity, above the cards): the state's `activity` block (null while
// webui.live.activity is off) gives a status code, the conditions that hold and the last decision
// events (codes and numbers, newest first). The sentences are built here from the page strings
// (`live_ev_<kind>_<reason>`, `live_why_<reason>`...), so the server stays language-free.
//
// Polling: the state timer is `state.timer` and the audio timer `liveState.audioTimer` (stopPolling
// clears both, so leaving the tab, logging out and showTab stop them), only while the document is
// visible. A `live_disabled` reply stops its poll; entering the tab or the page coming back into
// view starts both again. `liveState.serial` retires a request that was in flight when the
// tab was left, hidden or reopened, so a late reply neither draws nor re-arms the timer.

const LIVE_RETRY_MS = 5000;
const LIVE_PERCENT = 100;
const LIVE_METER_FLOOR_DB = -60;
const LIVE_SECONDS_PER_MINUTE = 60;
const LIVE_SECONDS_PER_HOUR = 3600;
const LIVE_MS_PER_S = 1000;
const LIVE_SCROLL_SLACK_PX = 2; // sub-pixel rounding: a log this close to its end is at the bottom
const LIVE_WORD_SOURCES = ["robot", "cloud"]; // whose recognizer gave a user turn's words (SPEC 12)
const liveState = { serial: 0, audioTimer: null, after: 0, epoch: null, ui: null, activity: null, resync: 0, reply: { rttMs: 0, receivedMs: 0 } };
const liveVideo = { timer: null, ui: null, url: null, paused: false, chain: 0, running: null, pollMs: LIVE_RETRY_MS, idleMs: Infinity };
const liveBanner = { timer: null, serial: 0 };
const liveInput = { at: Date.now(), reported: 0 }; // reported 0: loading the page counts as input
for (const kind of ["pointerdown", "keydown", "wheel", "touchstart"]) {
  document.addEventListener(kind, () => { liveInput.at = Date.now(); }, { passive: true });
}

// The server lets a Live poll extend the idle session only when it carries this mark: a click,
// key or touch since the previous marked poll. An unattended tab then still times out after
// `webui.session_ttl_s` (SPEC 11A, 12); the 401 that follows brings back the login.
function liveActivity() {
  if (liveInput.at <= liveInput.reported) return {};
  liveInput.reported = liveInput.at;
  return { "X-RoboEmot-Active": "1" };
}

// Each card is { key, render(data) -> Node }. Slices T (audio, transcript) and U (video) add theirs
// here and read their own part of `data` (or poll their own endpoint from `render`).
const LIVE_CARDS = [
  { key: "mood", render: liveMoodCard },
  { key: "conversation", render: liveConversationCard },
  { key: "modes", render: liveModesCard },
  { key: "attention", render: liveAttentionCard },
  { key: "reflexes", render: liveReflexesCard },
  { key: "motion", render: liveMotionCard },
  { key: "imu", render: liveImuCard },
  { key: "beat", render: liveBeatCard },
  { key: "system", render: liveSystemCard },
  { key: "video", render: liveVideoCard },
  { key: "surroundings", render: liveSurroundingsCard },
];

function liveRow(label, ...value) {
  return el("p", { class: "live-row" }, el("span", { class: "sl-eyebrow" }, label), " ", ...value);
}

function liveNumber(value) {
  return num(value, 2);
}

function liveMoodCard(d) {
  const m = d.mood;
  const parts = [
    el("p", {}, badge(word("affect_label_", m.label), "info")),
    liveRow(t("live_valence"), liveNumber(m.valence)),
    liveRow(t("live_arousal"), liveNumber(m.arousal)),
    liveRow(t("live_intensity"), liveNumber(m.intensity)),
  ];
  if (m.circadian) {
    let name = state.strings["live_circ_" + m.circadian.state] || m.circadian.state;
    const why = m.circadian.reason ? state.strings["live_circ_reason_" + m.circadian.reason] : null;
    if (why) name += " (" + why + ")";
    parts.push(liveRow(t("live_energy"), name));
    if (m.circadian.sleepiness !== null) {
      parts.push(progress(t("live_energy"), Math.round((1 - m.circadian.sleepiness) * LIVE_PERCENT), LIVE_PERCENT));
    }
    if (m.circadian.nap_held) parts.push(liveRow(t("live_nap_next"), t("live_nap_held")));
    else if (Number.isFinite(m.circadian.nap_in_s)) parts.push(liveRow(t("live_nap_next"), t("live_nap_in", { n: liveCountdown(m.circadian.nap_in_s) })));
    if (m.circadian.quiet) parts.push(liveQuietRow(m.circadian.quiet));
  } else {
    parts.push(el("p", { class: "hint" }, t("live_circ_off")));
  }
  return card(t("tab_live"), t("live_mood"), parts);
}

function liveConversationCard(d) {
  const c = d.conversation;
  const tone = { idle: "info", listening: "info", thinking: "warning", speaking: "success" }[c.phase] || "info";
  const parts = [el("p", {}, badge(state.strings["live_phase_" + c.phase] || c.phase, tone))];
  if (c.elapsed_s !== null) {
    parts.push(liveRow(t("live_route"), c.route === null ? t("live_route_pending") : c.route));
    parts.push(el("p", { class: "hint" }, t("live_elapsed", { n: num(c.elapsed_s, 1) })));
  }
  return card(t("tab_live"), t("live_conversation"), parts);
}

function liveModesCard(d) {
  const m = d.modes;
  const paused = m.paused.map((p) => state.strings["live_part_" + p] || p).join(", ");
  return card(t("tab_live"), t("live_modes"),
    el("div", { class: "row" },
      badge(t(m.asleep ? "live_motors_off" : "live_motors_on"), m.asleep ? "warning" : "success"),
      m.rest ? [badge(word("live_rest_", m.rest), "info")] : [],
      m.alone ? [badge(t("live_alone"), "info")] : [],
      badge(t(m.online ? "live_online" : "live_offline"), m.online ? "success" : "danger"),
      d.audio_egress ? [badge(t("live_audio_egress"), "warning")] : []),
    liveRow(t("live_paused"), paused || t("live_paused_none")),
    liveRow(t("live_in_view"), String(m.people)),
    liveRow(t("live_persona"), m.persona));
}

function liveAttentionCard(d) {
  const a = d.attention;
  const parts = [el("p", {}, t("live_people", { n: a.count }))];
  if (a.count === 0) parts.push(el("p", { class: "hint" }, t("live_nobody")));
  if (a.faces.length) {
    parts.push(el("ul", {}, a.faces.map((f) =>
      el("li", {}, f.name === null ? t("live_unknown") : f.name, f.target ? [" ", badge(t("live_gaze"), "info")] : []))));
  }
  if (a.count > a.faces.length) parts.push(el("p", { class: "hint" }, tn("live_more", a.count - a.faces.length)));
  return card(t("tab_live"), t("live_attention"), parts);
}

function liveReflexesCard(d) {
  const last = d.reflexes.last;
  return card(t("tab_live"), t("live_reflexes"), el("p", {},
    last ? t("live_reflex_last", { name: word("live_reflex_name_", last.name), n: num(last.age_s, 1) }) : t("live_reflex_none")));
}

function liveMotionCard(d) {
  const s = d.motion.state;
  const tone = { writing: "success", external: "warning", held: "warning", motors_off: "info" }[s] || "info";
  return card(t("tab_live"), t("live_motion"), el("p", {}, badge(state.strings["live_motion_" + s] || s, tone)));
}

// IMU card: the monitor's tilt and picked-up flags and its source's read errors; an off hint on a
// robot without an IMU (`imu` null, or missing from an older server).
function liveImuCard(d) {
  const m = d.imu;
  if (m == null) return card(t("tab_live"), t("live_imu"), el("p", { class: "hint" }, t("live_imu_off")));
  return card(t("tab_live"), t("live_imu"),
    el("div", { class: "row" },
      badge(t(m.tilted ? "live_imu_tilted" : "live_imu_level"), m.tilted ? "warning" : "success"),
      badge(t(m.picked_up ? "live_imu_picked_up" : "live_imu_on_base"), m.picked_up ? "warning" : "success")),
    liveRow(t("live_imu_errors"), String(m.errors)));
}

// Surroundings card (SPEC 8, Surroundings snapshots): the room picture last sent (views joined
// left to right), the image route that described it (or last tried) and what it said; the image
// routes in priority order with the ones skipped until tomorrow (a 429, 400 or 415) and their
// reason code. Codes, counts, view count, span, sizes and scores always; the description and the
// last picture only with the video preview on (the server sends `described` then). The picture
// is fetched once per new picture (its view count, size and score), kept as a blob URL; text is
// set as text, never parsed as markup.
const liveSnap = { key: null, url: null };
const LIVE_SURR_TONE = { on: "success", paused: "warning", no_vision: "warning", offline: "danger", route_unavailable: "warning", daily_limit: "warning" };

function liveSurroundingsCard(d) {
  const s = d.surroundings;
  if (!s) return null;
  const parts = [el("p", {}, badge(liveWord("live_surr_state_", s.state), LIVE_SURR_TONE[s.state] || "info"),
    s.route ? " " + s.route : "")];
  if (s.routes && s.routes.length > 1) {
    parts.push(liveRow(t("live_surr_routes"), s.routes.map(liveSurrRoute).join(", ")));
  } else if (s.routes && s.routes.length === 1 && s.routes[0].skipped) {
    parts.push(el("p", { class: "hint" }, liveSurrRoute(s.routes[0])));
  }
  if (s.paused_s > 0) parts.push(el("p", { class: "hint" }, t("live_surr_paused", { n: num(s.paused_s, 0) })));
  if (s.last) {
    parts.push(liveRow(t("live_surr_last"), t("live_surr_last_value", {
      views: liveSurrViews(s.last), n: num(s.last.age_s, 0),
      kb: num(s.last.bytes / 1024, 1), score: num(s.last.sharpness, 0),
    })));
    if (s.last.outcome) parts.push(liveRow(t("live_surr_outcome"), liveSurrOutcome(s.last.outcome, s.last.detail, s.last.route) + liveSurrCut(s.last.cut)));
  } else {
    parts.push(el("p", { class: "hint" }, t("live_surr_none")));
  }
  const said = s.described;
  if (said && said.room) parts.push(liveRow(t("live_surr_room"), said.room));
  const counts = Object.entries(s.counts || {}).filter(([, n]) => n > 0);
  if (counts.length) parts.push(el("p", { class: "hint" }, counts.map(([k, n]) => k + " " + n).join(", ")));
  if (said && s.last) parts.push(liveSnapshot(s.last));
  if (s.history && s.history.length) {
    parts.push(el("details", {}, el("summary", {}, t("live_surr_history", { n: s.history.length })),
      el("ol", {}, s.history.map((h) => el("li", {},
        liveSurrViews(h) + ", " + t("live_surr_ago", { n: num(h.age_s, 0) }) + ": ",
        h.text || liveSurrOutcome(h.outcome, h.detail, h.route),
        h.text && h.route ? " (" + t("live_surr_via", { route: h.route }) + ")" : "", liveSurrCut(h.cut))))));
  }
  const node = card(t("tab_live"), t("live_surroundings"), parts);
  node.id = "live-surroundings-card";
  return node;
}

// A picture's view count and span: "4 views over 237°".
function liveSurrViews(p) {
  return t("live_surr_views", { views: num(p.views, 0), span: num(p.span_deg, 0) });
}

// A picture's outcome in words, with the reason of a failure and the route: "failed (timed out),
// via gemini".
function liveSurrOutcome(outcome, detail, route) {
  const word = liveWord("live_surr_outcome_", outcome);
  const text = detail ? word + " (" + liveWord("live_surr_detail_", detail) + ")" : word;
  return route ? text + ", " + t("live_surr_via", { route }) : text;
}

// The routes whose reply was cut by the token cap for a picture, as a clause: "; cut by the
// token cap: Claude". Empty without one (or from a server before the field).
function liveSurrCut(cut) {
  return cut && cut.length ? "; " + t("live_surr_cut", { routes: cut.join(", ") }) : "";
}

// One image route's status: "gemini: skipped until tomorrow (http_429)", "claude: ready".
function liveSurrRoute(r) {
  if (r.skipped) return r.route + ": " + t("live_surr_route_skipped", { code: r.reason || "" });
  if (r.paused_s > 0) return r.route + ": " + t("live_surr_route_paused", { n: num(r.paused_s, 0) });
  return r.route + ": " + t("live_surr_route_ready");
}

function liveSnapshot(last) {
  const key = last.views + ":" + last.bytes + ":" + last.sharpness;
  if (liveSnap.key !== key) { liveSnap.key = key; liveFetchSnapshot(key); }
  return liveSnap.url
    ? el("img", { src: liveSnap.url, alt: t("live_surr_image_alt"), class: "live-video" })
    : el("p", { class: "hint" }, t("live_surr_loading"));
}

async function liveFetchSnapshot(key) {
  try {
    const resp = await request("/api/live/surroundings.jpg", { method: "GET", credentials: "same-origin", cache: "no-store" });
    if (!resp.ok || liveSnap.key !== key) return;
    const blob = await resp.blob();
    if (liveSnap.key !== key) return;
    if (liveSnap.url !== null) URL.revokeObjectURL(liveSnap.url);
    liveSnap.url = URL.createObjectURL(blob);
  } catch (e) {
    liveSnap.key = null; // the next poll asks again
  }
}

function liveHasBeat(block) {
  return Number.isFinite(block.tempo_bpm) && block.tempo_bpm > 0 && Number.isFinite(block.beat_age_s);
}

// The block the circle and the tempo follow: the dance while it follows a beat, else the music.
function liveBeatNow(music, dance) {
  if (dance != null && dance.state === "active" && liveHasBeat(dance)) return dance;
  return music != null && music.playing && liveHasBeat(music) ? music : null;
}

// How old the reported phase is by now: half the round trip plus the time since the reply came.
function liveReplyAgeS() {
  const { rttMs, receivedMs } = liveState.reply;
  return (rttMs / 2 + performance.now() - receivedMs) / LIVE_MS_PER_S;
}

// The circle that beats. A new element starts its CSS animation at the phase the server just
// reported: that is the resync, and the browser animates in between. An equal delay does not mean
// the running animation is in phase (the time since it started counts too), so a beating pulse
// carries a new `data-resync` on every build: the beat card never equals the one on screen and
// liveKeep replaces it. A still pulse has no animation and is kept like any other card.
function liveBeatPulse(beat) {
  if (beat === null) return el("span", { class: "live-pulse", id: "live-pulse", "aria-hidden": "true" });
  const period = LIVE_SECONDS_PER_MINUTE / beat.tempo_bpm;
  const age = (beat.beat_age_s + liveReplyAgeS()) % period;
  liveState.resync += 1;
  return el("span", {
    class: "live-pulse live-pulse--on", id: "live-pulse", "aria-hidden": "true", "data-resync": liveState.resync,
    style: {
      "--live-beat-period": period.toFixed(3) + "s",
      "--live-beat-delay": (-age).toFixed(3) + "s",
    },
  });
}

// A bar for a share in [0, 1], whatever the server sends.
function liveShare(label, share) {
  const pct = Math.round(Math.min(Math.max(Number.isFinite(share) ? share : 0, 0), 1) * LIVE_PERCENT);
  return el("div", { class: "live-meter" }, el("span", { class: "sl-eyebrow" }, label), progress(label, pct, LIVE_PERCENT));
}

function liveBeatMusic(music, beat) {
  const m = music == null ? {} : music;
  return [
    liveRow(t("live_tempo"), beat === null ? t("live_none") : t("live_bpm", { n: Math.round(beat.tempo_bpm) })),
    liveRow(t("live_music"), t(m.playing ? "live_yes" : "live_no")),
    liveShare(t("live_music_confidence"), m.confidence),
  ];
}

// The quiet hours: the window, a badge while they hold, and the time to their next edge.
function liveQuietRow(q) {
  const value = [q.start + "–" + q.end];
  if (q.active) value.push(" ", badge(t("live_quiet_active"), "info"));
  if (Number.isFinite(q.change_in_s)) {
    value.push(" · " + t(q.active ? "live_quiet_ends" : "live_quiet_starts", { n: liveCountdown(q.change_in_s) }));
  }
  return liveRow(t("live_quiet"), ...value);
}

// A time left as a clock: m:ss below an hour, h:mm:ss from an hour, whole seconds rounded.
function liveCountdown(seconds) {
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / LIVE_SECONDS_PER_HOUR);
  const m = Math.floor((total % LIVE_SECONDS_PER_HOUR) / LIVE_SECONDS_PER_MINUTE);
  const ss = String(total % LIVE_SECONDS_PER_MINUTE).padStart(2, "0");
  return h > 0 ? h + ":" + String(m).padStart(2, "0") + ":" + ss : m + ":" + ss;
}

// An age as the page shows it: seconds up to a minute, then whole minutes, then whole hours.
function liveAccentAgo(seconds) {
  if (seconds < LIVE_SECONDS_PER_MINUTE) return t("live_dance_accent_ago", { n: num(seconds, 1) });
  if (seconds < LIVE_SECONDS_PER_HOUR) return t("live_dance_accent_ago_min", { n: Math.floor(seconds / LIVE_SECONDS_PER_MINUTE) });
  return t("live_dance_accent_ago_h", { n: Math.floor(seconds / LIVE_SECONDS_PER_HOUR) });
}

function liveBeatDance(dance) {
  const d = dance == null ? {} : dance;
  const active = d.state === "active";
  return [
    liveRow(t("live_dance"), badge(word("live_dance_state_", active ? "active" : "idle"), active ? "success" : "info")),
    d.source == null ? [] : [liveRow(t("live_dance_source"), word("live_dance_source_", d.source))],
    liveShare(t("live_dance_bob"), d.bob),
    liveShare(t("live_dance_sway"), d.sway),
    liveRow(t("live_dance_accent"), Number.isFinite(d.last_accent_age_s) ? liveAccentAgo(d.last_accent_age_s) : t("live_none")),
  ];
}

function liveBeatCard(d) {
  const beat = liveBeatNow(d.music, d.dance);
  const node = card(t("tab_live"), t("live_beat"), liveBeatPulse(beat), liveBeatMusic(d.music, beat), liveBeatDance(d.dance));
  node.id = "live-beat-card";
  return node;
}

// One hardware line, its numbers in the page language as the server rounded them; none without `n`.
function liveSystemLine(key, values) {
  if (values.n == null) return [];
  return [el("p", {}, t(key, Object.fromEntries(Object.entries(values).map(([k, v]) => [k, numAsSent(v)]))))];
}

function liveThrottling(state) {
  if (state == null) return [];
  const now = state.now.length > 0;
  const shown = now ? state.now : state.since_boot;
  if (shown.length === 0) return [liveRow(t("live_throttle"), badge(t("live_throttle_ok"), "success"))];
  const names = shown.map((n) => word("live_throttle_flag_", n)).join(", ");
  return [liveRow(t("live_throttle"), badge(t(now ? "live_throttle_active" : "live_throttle_past", { names }), now ? "danger" : "warning"))];
}

function liveSystemCpu(cpu) {
  const c = cpu == null ? {} : cpu;
  return [
    liveSystemLine("live_cpu_load", { n: c.percent }),
    c.freq_max_mhz == null
      ? liveSystemLine("live_cpu_freq", { n: c.freq_mhz })
      : liveSystemLine("live_cpu_freq_max", { n: c.freq_mhz, max: c.freq_max_mhz }),
  ];
}

function liveSystemHost(s) {
  const memory = s.memory == null ? {} : s.memory;
  const disk = s.disk == null ? {} : s.disk;
  const wifi = s.wifi == null ? {} : s.wifi;
  return [
    liveSystemLine("live_memory", { n: memory.percent }),
    liveSystemLine("live_swap", { n: memory.swap_percent }),
    liveSystemLine("live_disk", { n: disk.percent, free: disk.free_gb }),
    liveSystemLine("live_wifi", { n: wifi.signal_dbm, q: wifi.link_quality }),
  ];
}

function liveSystemProcess(process) {
  const p = process == null ? {} : process;
  return [
    liveSystemLine("live_process_cpu", { n: p.cpu_percent }),
    p.rss_mb == null ? [] : [el("p", {}, tn("live_process_mem", p.threads, { n: numAsSent(p.threads), mb: numAsSent(p.rss_mb) }))],
  ];
}

function liveSystemCard(d) {
  const s = d.system;
  const temp = s.cpu_temp_c === null ? t("live_cpu_temp_none") : t("live_cpu_temp", { n: numAsSent(s.cpu_temp_c) });
  return card(t("tab_live"), t("live_system"), el("p", {}, temp),
    liveSystemCpu(s.cpu), liveThrottling(s.throttling), liveSystemHost(s), liveSystemProcess(s.process));
}

function liveDisabledView(box) {
  liveRenderActivity(null);
  box.replaceChildren(card(t("tab_live"), t("live_disabled_title"), el("p", {}, t("live_disabled_body"))));
}

// A detached copy of each node liveKeep put on screen, as it was built: the on-screen node gains
// classes and children from the page (eyebrow glyphs) and the effects runtime, so it is never
// compared itself. A node it is equal to was built from the same data.
const liveBuilt = new WeakMap();
const liveInert = document.implementation.createHTMLDocument(""); // a copy here loads no image

// Makes `fresh` the children of `box`, in order, keeping each child on screen whose build equals
// the new one (isEqualNode: element names, attributes, the CSSOM style as its style attribute, and
// text). Only the children that changed are replaced, in place; a node that is already the one on
// screen (a card kept across polls, such as the video card) stays.
function liveKeep(box, fresh) {
  const pool = [...box.children];
  const want = fresh.map((node) => {
    const same = pool.findIndex((old) => old === node || (liveBuilt.has(old) && liveBuilt.get(old).isEqualNode(node)));
    if (same >= 0) return pool.splice(same, 1)[0];
    liveBuilt.set(node, liveInert.importNode(node, true));
    return node;
  });
  want.forEach((node, i) => { if (box.children[i] !== node) box.insertBefore(node, box.children[i] || null); });
  while (box.children.length > want.length) box.lastElementChild.remove();
}

function liveRender(box, data) {
  liveRenderActivity(data.activity || null);
  liveKeep(box, LIVE_CARDS.map((c) => c.render(data)).filter(Boolean));
}

// ---------------------------------------------------------------- what's happening

const LIVE_STATUS_TONE = {
  asleep: "warning", answering: "success", cut: "warning", waiting: "info", sending: "info",
  listening: "info", offline: "danger", cloud_down: "danger", napping: "info",
  resting: "info", alone: "info", idle: "info",
};

function liveActivityBox() {
  return document.getElementById("live-activity") || el("div");
}

// A field as the sentence shows it: "-" for none, yes / no, a number with at most one decimal,
// a code worded (`live_code_<code>`, else as it is).
function liveValue(v) {
  if (v === null || v === undefined) return t("live_none");
  if (typeof v === "boolean") return t(v ? "live_yes" : "live_no");
  if (typeof v === "number") return num(v, Number.isInteger(v) ? 0 : 1);
  return word("live_code_", v);
}

function liveHas(key) {
  return Object.prototype.hasOwnProperty.call(state.strings, key);
}

// `key` filled with every field of the event (a template uses each placeholder once), or the
// generic "kind: reason" when the page has no sentence for it.
function liveSentence(key, ev, extra) {
  const vars = {};
  for (const [k, v] of Object.entries(ev)) vars[k] = liveValue(v);
  Object.assign(vars, extra || {});
  return liveHas(key) ? t(key, vars) : t("live_ev_unknown", { kind: ev.kind, reason: ev.reason });
}

function liveWord(prefix, value) {
  return liveHas(prefix + value) ? t(prefix + value) : liveValue(value);
}

function liveCueText(ev) {
  const parts = [liveSentence("live_ev_cue_" + ev.cue, ev, { why: liveWord("live_why_", ev.reason) })];
  if (ev.failure) parts.push(liveSentence("live_fail_" + ev.failure, ev));
  if (ev.reset) parts.push(t("live_ev_reset_after", { reset: liveWord("live_reset_", ev.reset) }));
  if (ev.result && ev.result !== "played") parts.push(liveWord("live_res_", ev.result));
  return parts.join("; ");
}

function liveEventText(ev) {
  if (ev.kind === "cue") return liveCueText(ev);
  let key = "live_ev_" + ev.kind + "_" + ev.reason;
  const extra = {};
  if (ev.kind === "bargein" && ev.reason === "released" && ev.ducking === false) key += "_noduck";
  if (ev.kind === "unanswered" && ev.reason === "not_facing") {
    if (ev.facing === "cpu_high") key += "_busy";
    else if (ev.yaw_deg === null || ev.yaw_deg === undefined) key += "_none";
  }
  if (ev.conversation !== undefined) extra.conversation = liveWord("live_conv_", ev.conversation);
  if (ev.kind === "session" && ev.reason === "reset") extra.why = liveWord("live_reset_", ev.why);
  if (ev.voice !== undefined) extra.voice = liveWord("live_voice_", ev.voice);
  const { heard, ...codes } = ev;
  let text = liveSentence(key, codes, extra);
  if (ev.kind === "turn" && ev.failure) text += "; " + liveSentence("live_fail_" + ev.failure, codes);
  const local = ev.kind === "unanswered" && ev.reason === "media";
  return liveHeard(text, heard, local ? "live_ev_heard_local" : "live_ev_heard");
}

// A recognizer's words an event carries (`heard`, only with the live transcript on: the server's
// of an unconfirmed wake over the radio, the local final of a radio rejection, worded by `key`)
// appended as they are, filled alone so no word is read as a placeholder or a code.
function liveHeard(text, heard, key) {
  return typeof heard === "string" && heard ? text + "; " + t(key, { heard }) : text;
}

function liveEventRow(ev) {
  const stamp = when(ev.t * 1000, true);
  const count = ev.count > 1 ? [" ", badge(t("live_activity_count", { n: ev.count }), "info")] : [];
  return el("li", { class: "live-event", "data-kind": ev.kind, "data-reason": ev.reason },
    el("span", { class: "sl-eyebrow" }, stamp), " ", liveEventText(ev), count);
}

// The activity card, built once per view: its status line is one live region that is always there
// (a region inserted with its content is not announced), and its notes and events are kept.
function liveActivityBuild(box) {
  const status = el("p", { id: "live-status", role: "status", "aria-live": "polite" });
  const notes = el("div", { class: "stack" });
  const list = el("ul", { class: "sl-list live-events", id: "live-events" });
  const none = el("p", { class: "hint", id: "live-events-empty" }, t("live_activity_empty"));
  box.replaceChildren(card(t("tab_live"), t("live_activity"),
    el("p", { class: "sl-eyebrow" }, t("live_activity_now")), status, notes,
    el("p", { class: "sl-eyebrow" }, t("live_activity_recent")), list, none,
    el("p", { class: "hint" }, t("live_activity_note"))));
  liveState.activity = { status, notes, list, none };
}

function liveRenderActivity(a) {
  const box = liveActivityBox();
  if (a === null) { box.replaceChildren(); liveState.activity = null; return; }
  if (liveState.activity === null || !box.contains(liveState.activity.status)) liveActivityBuild(box);
  const ui = liveState.activity;
  if (ui.status.dataset.status !== a.status) {
    ui.status.dataset.status = a.status;
    ui.status.replaceChildren(badge(liveWord("live_status_", a.status), LIVE_STATUS_TONE[a.status] || "info"));
  }
  liveKeep(ui.notes, a.notes.map((n) => el("p", { class: "hint live-note" },
    t("live_note_" + n.code, { reason: liveValue(n.reason) }))));
  ui.notes.hidden = a.notes.length === 0;
  liveKeep(ui.list, a.events.map(liveEventRow));
  ui.list.hidden = a.events.length === 0;
  ui.none.hidden = a.events.length > 0;
}

// ---------------------------------------------------------------- stale data

// Per grid of polled cards: when its last good reply came.
const pollMarks = new WeakMap();
// The grids of the open view whose poll is failing, each with the error it reported. Polls of one
// view can fail with the same text (the robot is out of reach): that toast is theirs together.
const pollFailing = new Map();

// A new polled view starts: the failures of the one before are not its own.
function pollForget() {
  pollFailing.clear();
}

// `grid` stops failing: its toast goes, unless another grid still fails with the same text.
function pollRecovered(grid) {
  const message = pollFailing.get(grid);
  pollFailing.delete(grid);
  if (message !== undefined && ![...pollFailing.values()].includes(message)) noticeWithdraw(message);
}

// The kit warning callout a polled view shows while its cards are old; `grids` are the ids of the
// grids it speaks for. Hidden until one of them is stale.
function staleNote(id, grids) {
  const note = el("div", { class: "sl-callout sl-callout--warning", id, "data-stale-for": grids.join(" ") }, el("div", { class: "sl-callout__body" }));
  note.hidden = true;
  return note;
}

// Shows each stale note with the oldest last good update among its stale grids, or hides it.
function staleNotesRefresh() {
  for (const note of document.querySelectorAll("[data-stale-for]")) {
    const since = note.dataset.staleFor.split(" ").map((id) => document.getElementById(id))
      .filter((grid) => grid && grid.getAttribute("aria-busy") === "true")
      .map((grid) => (pollMarks.get(grid) || {}).goodMs).filter(Number.isFinite);
    note.hidden = since.length === 0;
    const text = since.length ? t("stale_since", { at: when(Math.min(...since), true) }) : "";
    if (note.firstChild.textContent !== text) note.firstChild.textContent = text;
  }
}

// A good reply for `grid`: its cards are current again, and its own failure toast goes.
function pollGood(grid) {
  pollRecovered(grid);
  pollMarks.set(grid, { goodMs: Date.now() });
  grid.removeAttribute("aria-busy");
  staleNotesRefresh();
}

// A failed poll for `grid`: the toast reports `message` when the grid starts failing (or fails in
// a new way), not on every retry, and not when another grid already reported the same text. The
// cards that stay on screen are marked as old.
function pollFailed(grid, message) {
  const was = pollFailing.get(grid);
  const shared = [...pollFailing].some(([other, text]) => other !== grid && text === message);
  pollFailing.set(grid, message);
  if (was !== message && !shared) notice(message, true);
  grid.setAttribute("aria-busy", "true");
  staleNotesRefresh();
}

// The grid's cards were replaced by a state the server named (off, unavailable): nothing is stale.
function pollReset(grid) {
  pollRecovered(grid);
  pollMarks.delete(grid);
  grid.removeAttribute("aria-busy");
  staleNotesRefresh();
}

// True while a request started for `serial` may still draw and re-arm the timer.
function liveActive(serial) {
  return serial === liveState.serial && state.tab === "live" && state.csrf !== null && document.visibilityState === "visible";
}

async function livePoll(box, serial) {
  clearTimeout(state.timer);
  state.timer = null;
  if (!liveActive(serial)) return;
  let delay = LIVE_RETRY_MS;
  try {
    const sentMs = performance.now();
    const data = await api("GET", "/api/live/state", undefined, liveActivity());
    if (!liveActive(serial)) return;
    const receivedMs = performance.now();
    liveState.reply = { rttMs: receivedMs - sentMs, receivedMs };
    liveRender(box, data);
    pollGood(box);
    delay = data.poll_ms || LIVE_RETRY_MS;
  } catch (err) {
    if (!liveActive(serial)) return;
    if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
    if (err.message === "live_disabled") {
      // Off until the owner turns it on: no retry. Entering the tab or the page coming back into
      // view asks again (liveView, liveResume).
      liveDisabledView(box);
      pollReset(box);
      liveStopVideo(true);
      return;
    }
    else if (err.message === "live_unavailable") {
      liveActivityBox().replaceChildren();
      box.replaceChildren(card(t("tab_live"), t("live_title"), el("p", {}, explain(err))));
      pollReset(box);
    }
    else pollFailed(box, explain(err));
  }
  state.timer = setTimeout(() => livePoll(box, serial), delay);
}

// ---------------------------------------------------------------- video card

function liveRevokeVideo() {
  if (liveVideo.url !== null) URL.revokeObjectURL(liveVideo.url);
  liveVideo.url = null;
  if (liveVideo.ui) {
    liveVideo.ui.img.removeAttribute("src");
    liveVideo.ui.img.hidden = true;
  }
}

// `drop`: also forget the card and the picture (leaving the tab, hiding the page, logging out).
function liveStopVideo(drop) {
  clearTimeout(liveVideo.timer);
  liveVideo.timer = null;
  liveVideo.running = null;
  liveVideo.chain += 1;
  if (drop) {
    liveRevokeVideo();
    liveVideo.ui = null;
    liveVideo.paused = false;
  }
}

function liveVideoText(text) {
  const ui = liveVideo.ui;
  if (!ui) return;
  ui.text.textContent = text;
  ui.text.hidden = text === "";
}

function liveShowFrame(blob) {
  const ui = liveVideo.ui;
  if (!ui) return;
  const old = liveVideo.url;
  liveVideo.url = URL.createObjectURL(blob);
  ui.img.src = liveVideo.url;
  ui.img.hidden = false;
  if (old !== null) URL.revokeObjectURL(old);
  liveVideoText("");
}

function liveVideoBuild() {
  const img = el("img", { class: "live-video", alt: t("live_video_alt"), id: "live-video-img" });
  img.hidden = true;
  const text = el("p", { class: "hint", id: "live-video-text" });
  text.hidden = true;
  const pause = button(t("live_video_pause"), "plain", () => liveVideoToggle(), { small: true, attrs: { id: "live-video-pause" } });
  const node = card(t("tab_live"), t("live_video"), img, text, pause, el("p", { class: "hint" }, t("live_video_note")));
  node.id = "live-video-card";
  liveVideo.ui = { node, img, text, pause };
}

function liveVideoToggle() {
  const ui = liveVideo.ui;
  if (!ui) return;
  liveInput.at = Date.now();
  liveVideo.paused = !liveVideo.paused;
  ui.pause.textContent = t(liveVideo.paused ? "live_video_resume" : "live_video_pause");
  if (liveVideo.paused) {
    liveStopVideo(false);
    liveRevokeVideo();
    liveVideoText(t("live_video_paused"));
  } else {
    liveVideoStart();
  }
}

// No click, key or touch for `idle_stop_ms`: stop streaming and wait for Resume.
function liveVideoIdleStop() {
  const ui = liveVideo.ui;
  if (!ui) return;
  liveVideo.paused = true;
  liveStopVideo(false);
  liveRevokeVideo();
  ui.pause.textContent = t("live_video_resume");
  liveVideoText(t("live_video_idle"));
}

function liveVideoStart() {
  const serial = liveState.serial;
  if (liveVideo.running === serial || liveVideo.paused) return;
  liveVideo.running = serial;
  liveVideo.chain += 1;
  liveVideoPoll(serial, liveVideo.chain);
}

// True while the request chain `chain` (started for `serial`) may still draw and re-arm its timer.
function liveVideoLive(serial, chain) {
  return liveActive(serial) && liveVideo.chain === chain && !liveVideo.paused;
}

function liveVideoCard(d) {
  if (liveVideo.ui === null) liveVideoBuild();
  const v = d.video;
  if (!v.enabled) {
    liveStopVideo(false);
    liveRevokeVideo();
    liveVideoText(t("live_video_off"));
    liveVideo.ui.pause.hidden = true;
    return liveVideo.ui.node;
  }
  liveVideo.ui.pause.hidden = false;
  liveVideo.pollMs = v.poll_ms;
  liveVideo.idleMs = v.idle_stop_ms;
  liveVideoStart();
  return liveVideo.ui.node;
}

async function liveVideoPoll(serial, chain) {
  liveVideo.timer = null;
  if (!liveVideoLive(serial, chain)) return;
  if (Date.now() - liveInput.at > liveVideo.idleMs) { liveVideoIdleStop(); return; }
  let delay = liveVideo.pollMs;
  try {
    const resp = await request("/api/live/frame.jpg", { method: "GET", credentials: "same-origin", cache: "no-store", headers: liveActivity() });
    if (!liveVideoLive(serial, chain)) return;
    if (resp.ok) {
      const blob = await resp.blob();
      if (!liveVideoLive(serial, chain)) return;
      liveShowFrame(blob);
    } else {
      let code = "generic";
      try { code = (await resp.json()).error || code; } catch (e) { code = "generic"; }
      if (!liveVideoLive(serial, chain)) return;
      if (resp.status === 401 && code === "unauthorized") { await boot(); return; }
      liveRevokeVideo();
      liveVideoText(state.strings["err_" + code] || t("err_generic"));
      if (code !== "video_no_frame") delay = Math.max(delay, LIVE_RETRY_MS);
    }
  } catch (e) {
    if (!liveVideoLive(serial, chain)) return;
    liveRevokeVideo();
    liveVideoText(e.message === "unreachable" ? explain(e) : t("err_generic"));
    delay = Math.max(delay, LIVE_RETRY_MS);
  }
  liveVideo.timer = setTimeout(() => liveVideoPoll(serial, chain), delay);
}

// ---------------------------------------------------------------- banner

function liveBannerStop() {
  clearTimeout(liveBanner.timer);
  liveBanner.timer = null;
  liveBanner.serial += 1;
  const box = document.getElementById("live-video-banner");
  if (box) box.hidden = true;
  jointBanner("");
}

// The joint warning as the server worded it, or "" to hide the banner.
function jointBanner(text) {
  const box = document.getElementById("joint-fault-banner");
  if (!box) return;
  const body = box.querySelector(".sl-callout__body");
  if (body.textContent !== text) body.textContent = text;
  box.hidden = text === "";
}

function liveBannerActive(serial) {
  return serial === liveBanner.serial && state.csrf !== null && document.visibilityState === "visible";
}

async function liveBannerPoll(serial) {
  clearTimeout(liveBanner.timer);
  liveBanner.timer = null;
  if (!liveBannerActive(serial)) return;
  let delay = LIVE_RETRY_MS;
  try {
    const data = await api("GET", "/api/live/viewers");
    if (!liveBannerActive(serial)) return;
    const box = document.getElementById("live-video-banner");
    box.hidden = !data.video_viewers_active;
    jointBanner(data.joint_warning || ""); // a failed poll leaves the last warning as it is
    delay = data.poll_ms || LIVE_RETRY_MS;
  } catch (err) {
    if (!liveBannerActive(serial)) return;
    if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
    document.getElementById("live-video-banner").hidden = false; // cannot tell: fail visible
  }
  liveBanner.timer = setTimeout(() => liveBannerPoll(serial), delay);
}

// Logged in: ask now, then at the interval the server names (called by the page shell).
function liveBannerStart() {
  liveBannerStop();
  const box = document.getElementById("live-video-banner");
  const body = box.querySelector(".sl-callout__body");
  body.textContent = t("live_video_banner");
  liveBannerPoll(liveBanner.serial);
}

document.addEventListener("visibilitychange", () => {
  if (state.csrf === null) return;
  if (document.visibilityState === "visible") liveBannerStart();
  else liveBannerStop();
});

// ---------------------------------------------------------------- audio cards

// `drop`: also forget the drawn rows and the activity card (leaving the tab, logging out), so
// their text is not kept.
function liveStopAudio(drop) {
  clearTimeout(liveState.audioTimer);
  liveState.audioTimer = null;
  if (drop) { liveState.ui = null; liveState.activity = null; }
}

function liveMeter(label) {
  const bar = progress(label, 0, LIVE_PERCENT);
  const text = el("span", { class: "hint" });
  return { bar, text, node: el("div", { class: "live-meter" }, el("span", { class: "sl-eyebrow" }, label), " ", text, bar) };
}

function liveSetMeter(meter, level) {
  const ok = level.state === "ok" && level.db !== null;
  const span = -LIVE_METER_FLOOR_DB;
  const pct = ok ? Math.round(Math.min(Math.max((level.db - LIVE_METER_FLOOR_DB) / span, 0), 1) * LIVE_PERCENT) : 0;
  const text = ok ? t("live_db", { n: num(level.db, 1) }) : t("live_level_" + level.state);
  meter.bar.setAttribute("aria-valuenow", pct);
  meter.bar.setAttribute("aria-valuetext", text); // the level in dBFS, or its state: not a percentage
  meter.bar.style.setProperty("--sl-progress", pct + "%");
  meter.text.textContent = text;
}

function liveAudioBuild(box) {
  const mic = liveMeter(t("live_mic"));
  const out = liveMeter(t("live_out"));
  const floor = el("p", { class: "hint" });
  const levelsCard = card(t("tab_live"), t("live_levels"), mic.node, out.node, floor, el("p", { class: "hint" }, t("live_levels_note")));
  levelsCard.id = "live-levels";
  const list = el("div", { class: "live-transcript", id: "live-transcript", role: "log", "aria-live": "polite", "aria-label": t("live_transcript"), tabindex: "0" });
  const off = el("p", { class: "hint" }, t("live_transcript_off"));
  const none = el("p", { class: "hint" }, t("live_transcript_empty"));
  const clear = button(t("live_transcript_clear"), "plain", () => guarded(liveClearTranscript), { small: true, attrs: { id: "live-transcript-clear" } });
  const textCard = card(t("tab_live"), t("live_transcript"), off, none, list, clear, el("p", { class: "hint" }, t("live_transcript_note")));
  textCard.id = "live-transcript-card";
  box.replaceChildren(levelsCard, textCard);
  liveState.ui = { mic, out, floor, list, off, none, clear };
}

function liveAudioReset(box) {
  box.replaceChildren();
  liveState.ui = null;
  liveState.after = 0;
  liveState.epoch = null;
}

function liveTurnRow(turn) {
  const who = turn.who === "robot" || turn.who === "event" ? turn.who : "user";
  const stamp = when(turn.t * 1000, true);
  // a user turn says whose recognizer gave its words: the robot's own, or the cloud's transcript
  const source = who === "user" && LIVE_WORD_SOURCES.includes(turn.source) ? "_" + turn.source : "";
  const label = stamp + " " + t("live_transcript_" + who + source);
  const parts = [el("span", { class: "sl-eyebrow" }, label), " ", turn.text];
  if (turn.interrupted) parts.push(" ", badge(t("live_transcript_cut"), "warning"));
  return el("p", { class: "live-turn live-turn--" + who, "data-seq": turn.seq }, parts);
}

// A reply grows and can be trimmed after the page first saw it: the same `seq` comes again with its
// new text and replaces its row; an empty text (nothing of it was heard) removes the row.
function liveUpsertTurn(list, turn) {
  const key = String(turn.seq);
  const old = [...list.children].find((row) => row.dataset.seq === key);
  if (turn.text === "") { if (old) old.remove(); return; }
  if (old) old.replaceWith(liveTurnRow(turn));
  else list.append(liveTurnRow(turn));
}

function liveRenderTranscript(ui, tr) {
  ui.off.hidden = tr.enabled;
  ui.clear.hidden = !tr.enabled;
  ui.list.hidden = !tr.enabled;
  if (!tr.enabled) {
    ui.none.hidden = true;
    ui.list.replaceChildren();
    liveState.after = 0;
    liveState.epoch = tr.epoch;
    return;
  }
  const list = ui.list;
  const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight <= LIVE_SCROLL_SLACK_PX;
  if (liveState.epoch !== tr.epoch) ui.list.replaceChildren();
  liveState.epoch = tr.epoch;
  for (const turn of tr.turns) liveUpsertTurn(ui.list, turn);
  while (ui.list.firstChild && Number(ui.list.firstChild.dataset.seq) < tr.min_seq) ui.list.firstChild.remove();
  while (tr.max_turns > 0 && ui.list.children.length > tr.max_turns) ui.list.firstChild.remove();
  liveState.after = tr.rev;
  ui.none.hidden = ui.list.children.length > 0;
  if (tr.turns.length && atBottom) list.scrollTop = list.scrollHeight; // a reader scrolled up stays put
}

function liveAudioRender(box, data) {
  if (liveState.ui === null || !box.contains(liveState.ui.list)) liveAudioBuild(box);
  const ui = liveState.ui;
  liveSetMeter(ui.mic, data.levels.mic);
  liveSetMeter(ui.out, data.levels.out);
  ui.floor.hidden = data.levels.floor_db === null;
  ui.floor.textContent = data.levels.floor_db === null ? "" : t("live_floor", { n: num(data.levels.floor_db, 1) });
  liveRenderTranscript(ui, data.transcript);
}

async function liveClearTranscript() {
  await api("POST", "/api/live/transcript/clear", {});
  if (liveState.ui) liveState.ui.list.replaceChildren();
  if (liveState.ui) liveState.ui.none.hidden = false;
}

async function liveAudioPoll(box, serial) {
  liveStopAudio();
  if (!liveActive(serial)) return;
  let delay = LIVE_RETRY_MS;
  try {
    const epoch = liveState.epoch ? "&epoch=" + encodeURIComponent(liveState.epoch) : "";
    const data = await api("GET", "/api/live/audio?after=" + liveState.after + epoch, undefined, liveActivity());
    if (!liveActive(serial)) return;
    liveAudioRender(box, data);
    pollGood(box);
    delay = data.audio_poll_ms || LIVE_RETRY_MS;
  } catch (err) {
    if (!liveActive(serial)) return;
    if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
    if (err.message === "live_disabled" || err.message === "live_unavailable") { liveAudioReset(box); pollReset(box); }
    if (err.message === "live_disabled") return; // as the state poll: asked again on the next visit
    else pollFailed(box, explain(err));
  }
  liveState.audioTimer = setTimeout(() => liveAudioPoll(box, serial), delay);
}

// ---------------------------------------------------------------- LLM prompts panel

// A collapsed card under the audio cards (webui.live.prompts, opt-in): every request that left
// for a cloud LLM, as a terminal log (one `$ time → route (model) label` line, then the body).
// Polled from GET /api/live/prompts with the transcript's since-cursor, only while the panel is
// open, the tab visible and the flag on: an `enabled: false` reply shows the hint and stops the
// poll until the panel is opened again or the tab is entered again. Closing the panel, leaving the
// tab or hiding the page drops the drawn text.
// `chain` retires a request in flight when the panel is closed, reopened or its text dropped.
const livePrompts = { timer: null, after: 0, epoch: null, ui: null, chain: 0 };

function liveStopPrompts(drop) {
  clearTimeout(livePrompts.timer);
  livePrompts.timer = null;
  if (!drop) return;
  livePrompts.chain += 1;
  livePrompts.after = 0;
  livePrompts.epoch = null;
  if (livePrompts.ui) livePrompts.ui.log.replaceChildren();
}

function livePromptsBuild(box) {
  const log = el("div", { class: "live-prompts", id: "live-prompts-log", role: "log", "aria-label": t("live_prompts"), tabindex: "0", hidden: true });
  const off = el("p", { class: "hint", hidden: true }, t("live_prompts_off"));
  const none = el("p", { class: "hint", hidden: true }, t("live_prompts_empty"));
  const error = el("p", { class: "hint", hidden: true });
  const clear = button(t("live_prompts_clear"), "plain", () => guarded(livePromptsClear), { small: true, attrs: { id: "live-prompts-clear", hidden: true } });
  const body = el("div", { class: "stack", id: "live-prompts-body", hidden: true }, off, none, error, log, clear, el("p", { class: "hint" }, t("live_prompts_note")));
  const toggle = el("button", { type: "button", class: "sl-disclosure", id: "live-prompts-toggle", "aria-expanded": "false", "aria-controls": "live-prompts-body" }, t("live_prompts"));
  const ui = { open: false, toggle, body, log, off, none, error, clear };
  toggle.addEventListener("click", () => livePromptsOpen(ui, !ui.open));
  box.replaceChildren(el("section", { class: "sl-card", id: "live-prompts-card" }, el("h2", { class: "sl-card__title" }, toggle), body));
  livePrompts.ui = ui;
  liveStopPrompts(true);
}

function livePromptsOpen(ui, open) {
  ui.open = open;
  disclose(ui.toggle, ui.body, open);
  liveStopPrompts(true);
  if (open) livePromptsPoll(liveState.serial);
}

function livePromptRow(entry) {
  const head = "$ " + when(entry.t * 1000, true) + " → " + entry.route + " (" + entry.via + ") " + entry.label;
  return el("div", { class: "live-prompt", "data-seq": entry.seq },
    el("span", { class: "live-prompt__head" }, head), "\n", el("span", { class: "live-prompt__body" }, entry.text));
}

function livePromptsRender(ui, p) {
  ui.error.hidden = true;
  ui.off.hidden = p.enabled;
  ui.log.hidden = !p.enabled;
  ui.clear.hidden = !p.enabled;
  if (!p.enabled) {
    ui.none.hidden = true;
    liveStopPrompts(true);
    return;
  }
  const log = ui.log;
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight <= LIVE_SCROLL_SLACK_PX;
  if (livePrompts.epoch !== p.epoch) log.replaceChildren();
  livePrompts.epoch = p.epoch;
  for (const entry of p.entries) {
    const key = String(entry.seq);
    const old = [...log.children].find((row) => row.dataset.seq === key);
    if (old) old.replaceWith(livePromptRow(entry)); // an audio summary that grew
    else log.append(livePromptRow(entry));
  }
  while (log.firstChild && Number(log.firstChild.dataset.seq) < p.min_seq) log.firstChild.remove();
  while (p.max_entries > 0 && log.children.length > p.max_entries) log.firstChild.remove();
  livePrompts.after = p.rev;
  ui.none.hidden = log.children.length > 0;
  if (p.entries.length && atBottom) log.scrollTop = log.scrollHeight; // a reader scrolled up stays put
}

async function livePromptsPoll(serial) {
  liveStopPrompts();
  const ui = livePrompts.ui;
  if (!ui || !ui.open || !liveActive(serial)) return;
  const chain = livePrompts.chain;
  const current = () => liveActive(serial) && livePrompts.ui === ui && ui.open && livePrompts.chain === chain;
  let delay = LIVE_RETRY_MS;
  try {
    const epoch = livePrompts.epoch ? "&epoch=" + encodeURIComponent(livePrompts.epoch) : "";
    const data = await api("GET", "/api/live/prompts?after=" + livePrompts.after + epoch, undefined, liveActivity());
    if (!current()) return;
    livePromptsRender(ui, data.prompts);
    if (!data.prompts.enabled) return; // off: asked again when the panel or the tab is reopened
    delay = data.poll_ms || LIVE_RETRY_MS;
  } catch (err) {
    if (!current()) return;
    if (err.status === 401 && err.message === "unauthorized") { await boot(); return; }
    ui.error.textContent = explain(err);
    ui.error.hidden = false;
    if (err.message === "live_disabled" || err.message === "live_unavailable") return;
  }
  livePrompts.timer = setTimeout(() => livePromptsPoll(serial), delay);
}

// Stops the poll chain first (a reply in flight cannot repaint the wiped rows), then starts it
// again from the new epoch, whether or not the POST went through.
async function livePromptsClear() {
  liveStopPrompts(true);
  const ui = livePrompts.ui;
  try {
    await api("POST", "/api/live/prompts/clear", {});
    if (ui && livePrompts.ui === ui) ui.none.hidden = false;
  } finally {
    if (ui && livePrompts.ui === ui && ui.open) livePromptsPoll(liveState.serial);
  }
}

function liveView() {
  const view = document.getElementById("view");
  view.replaceChildren();
  const box = el("div", { class: "live-grid", id: "live-cards" });
  const audio = el("div", { class: "live-grid", id: "live-audio" });
  const prompts = el("div", { id: "live-prompts" });
  const activity = el("div", { id: "live-activity" });
  const stale = staleNote("live-stale", ["live-cards", "live-audio"]);
  view.append(el("div", { class: "stack" }, el("p", { class: "hint" }, t("live_intro")), stale, activity, box, audio, prompts));
  liveAudioReset(audio);
  livePromptsBuild(prompts);
  pollForget();
  const serial = ++liveState.serial;
  return Promise.all([livePoll(box, serial), liveAudioPoll(audio, serial)]);
}

// Back in view: keep the cards on screen (their last values) and only restart the polls.
function liveResume() {
  const box = document.getElementById("live-cards");
  const audio = document.getElementById("live-audio");
  if (!box || !audio) return liveView();
  liveState.after = 0; // turns may have changed while hidden: ask for the full list again
  liveState.epoch = null;
  const serial = ++liveState.serial;
  const polls = [livePoll(box, serial), liveAudioPoll(audio, serial)];
  if (livePrompts.ui && livePrompts.ui.open) polls.push(livePromptsPoll(serial)); // dropped on hide
  return Promise.all(polls);
}

// Hidden page: stop at once and retire the request in flight. Visible again: redraw and resume.
document.addEventListener("visibilitychange", () => {
  if (state.tab !== "live" || state.csrf === null) return;
  if (document.visibilityState === "visible") {
    guarded(async () => { await liveResume(); });
  } else {
    liveState.serial += 1;
    stopPolling();
  }
});
