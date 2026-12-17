import { mount } from "./kit/effects.js";
import { closeDialog, closeToast, mountLevel, openDialog, openToast, toggleDisclosure } from "./kit/motion.js";
import { ActivityView } from "./activity.js";
import { Ear, join, toWav } from "./ear.js";
import { SENTENCES, TRIES } from "./sentences.js";

const $ = (id) => document.getElementById(id);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];

/** Build an element. Text always goes in as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value != null) node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c != null));
  return node;
}

const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const seconds = (value) => (value == null ? "–" : value.toFixed(1));
const clock = (value) => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;

// ── Talking to the service ──────────────────────────────────────────────────

const KEY = "voice-api-key";
let askingForKey = null;

function askForKey() {
  askingForKey ??= new Promise((resolve) => {
    $("key-error").hidden = !sessionStorage.getItem(KEY);
    sessionStorage.removeItem(KEY);
    openDialog($("key-dialog"));
    $("key-form").onsubmit = async (event) => {
      event.preventDefault();
      sessionStorage.setItem(KEY, $("key").value);
      $("key").value = "";
      await closeDialog($("key-dialog"));
      askingForKey = null;
      resolve();
    };
  });
  return askingForKey;
}

async function call(path, { json, raw, ...options } = {}) {
  for (;;) {
    const headers = { ...options.headers };
    const key = sessionStorage.getItem(KEY);
    if (key) headers.Authorization = `Bearer ${key}`;
    if (json) headers["Content-Type"] = "application/json";
    let response;
    try {
      response = await fetch(path, { ...options, headers, body: json ? JSON.stringify(json) : options.body });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new Error("The service does not answer. Is it still running?");
    }
    if (response.status === 401) { await askForKey(); continue; }
    if (response.status === 204) return null;
    if (raw && response.ok) return response;
    const data = await response.json().catch(() => null);
    if (response.ok && data) return data;
    const detail = data?.detail;
    throw Object.assign(new Error(Array.isArray(detail) ? detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join(". ")
      : detail || `The service answered HTTP ${response.status}.`), { status: response.status });
  }
}

/** Read a live reply: one JSON object per line. */
async function* lines(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const parts = (rest + value).split("\n");
    rest = parts.pop();
    for (const part of parts) if (part) yield JSON.parse(part);
  }
}

function toast(tone, title, body) {
  const node = el("div", { class: `sl-toast sl-toast--${tone}` },
    el("div", { class: "sl-toast__content" }, el("p", { class: "sl-toast__title" }, title),
      body ? el("p", { class: "sl-toast__body" }, body) : null),
    el("button", { class: "sl-icon-btn sl-toast__dismiss", "aria-label": "Dismiss", onclick: close }, "×"));
  let closing = false;
  async function close() {
    if (closing) return;
    closing = true;
    await closeToast(node);
    node.remove();
  }
  $(tone === "danger" ? "alerts" : "toasts").append(node);
  openToast(node);
  const leave = () => (node.matches(":hover, :focus-within") ? setTimeout(leave, 1000) : close());
  if (tone !== "danger") setTimeout(leave, 5000);
}

// ── Playing sound ───────────────────────────────────────────────────────────

const ICONS = { play: "M5 3v10l8-5z", pause: "M5 3v10M11 3v10" };
let playing = null; // only one thing plays at a time

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const look = { viewBox: "0 0 16 16", width: 16, height: 16, fill: "none", stroke: "currentColor", "stroke-width": 1.5, "aria-hidden": "true" };
  for (const [key, value] of Object.entries(look)) svg.setAttribute(key, value);
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

const toBytes = (base64) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
const WAV_HEADER = 44; // bytes. The service always sends mono, 16-bit WAV

function toAudio(base64) {
  const audio = new Audio(URL.createObjectURL(new Blob([toBytes(base64)], { type: "audio/wav" })));
  audio.addEventListener("play", () => { if (playing !== audio) playing?.pause(); playing = audio; });
  return audio;
}

/** Browsers refuse to start sound until the page has been clicked. The play button then still works. */
const play = (audio) => audio.play().catch(() => {});

/** Plays passages one after the other, while later ones are still being made. */
class Passages extends EventTarget {
  #audio = new Audio();
  #parts = [];
  #at = 0;
  #complete = false;
  heard = 0; // how many passages were played at least for the larger part
  paused = true;

  constructor() {
    super();
    this.#audio.addEventListener("timeupdate", () => {
      if (this.#audio.currentTime > this.#audio.duration / 2) this.heard = Math.max(this.heard, this.#at + 1);
      this.#tell("timeupdate");
    });
    // The service puts the pauses into the passages.
    this.#audio.addEventListener("ended", () => { this.#at += 1; this.#load(0); });
  }

  #tell(name) { this.dispatchEvent(new Event(name)); }

  /** Start the current passage, or wait for it if it has not been made yet. */
  #load(from) {
    const part = this.#parts[this.#at];
    if (!part) {
      this.#audio.removeAttribute("src");
      this.#audio.load(); // also puts its clock back to zero
      if (this.#complete) {
        this.#at = 0;
        this.paused = true;
        this.#tell("ended");
      }
      this.#tell("timeupdate");
      return;
    }
    this.#audio.src = part.url;
    this.#audio.currentTime = from;
    if (!this.paused) this.#audio.play().catch((error) => { if (error.name === "NotAllowedError") this.pause(); });
    this.#tell("timeupdate");
  }

  add(base64) {
    const bytes = toBytes(base64);
    const rate = new DataView(bytes.buffer).getUint32(24, true);
    const last = this.#parts.at(-1);
    this.#parts.push({ bytes, rate, url: URL.createObjectURL(new Blob([bytes], { type: "audio/wav" })),
      start: last ? last.start + last.length : 0, length: (bytes.length - WAV_HEADER) / 2 / rate });
    if (this.#at === this.#parts.length - 1) this.#load(0);
    this.#tell("timeupdate");
  }

  finish() {
    this.#complete = true;
    if (this.#at >= this.#parts.length) this.#load(0);
  }

  set volume(value) { this.#audio.volume = value; }
  get unfinished() { return this.#at < this.#parts.length && this.heard < this.#parts.length; }
  get current() { return this.paused && !this.currentTime ? -1 : this.#at; }
  get duration() { const last = this.#parts.at(-1); return last ? last.start + last.length : 0; }
  get currentTime() {
    const part = this.#parts[this.#at];
    return part ? part.start + this.#audio.currentTime : this.duration;
  }

  set currentTime(time) {
    const at = this.#parts.findLastIndex((p) => p.start <= time);
    if (at < 0) return;
    this.#at = at;
    this.#load(Math.min(time - this.#parts[at].start, this.#parts[at].length));
  }

  /** Play from the start of one passage. */
  jump(at) {
    this.#at = at;
    this.#load(0);
    if (this.paused) this.play();
  }

  async play() {
    if (playing !== this) playing?.pause();
    playing = this;
    this.paused = false;
    this.#tell("play");
    if (this.#audio.getAttribute("src")) {
      await this.#audio.play().catch((error) => { if (error.name === "NotAllowedError") this.pause(); });
    } else this.#load(0);
  }

  pause() {
    this.paused = true;
    this.#audio.pause();
    this.#tell("pause");
  }

  /** Everything as one WAV file. */
  file() {
    const { bytes: first } = this.#parts[0];
    const sound = this.#parts.map(({ bytes }) => bytes.subarray(WAV_HEADER));
    const size = sound.reduce((sum, part) => sum + part.length, 0);
    const header = first.slice(0, WAV_HEADER);
    const view = new DataView(header.buffer);
    view.setUint32(4, size + WAV_HEADER - 8, true);
    view.setUint32(WAV_HEADER - 4, size, true);
    return new Blob([header, ...sound], { type: "audio/wav" });
  }

  release() {
    this.pause();
    for (const { url } of this.#parts) URL.revokeObjectURL(url);
  }
}

function player(audio) {
  const button = el("button", { class: "sl-icon-btn", type: "button", "aria-label": "Play",
    onclick: () => (audio.paused ? play(audio) : audio.pause()) }, icon("play"));
  const seek = el("input", { class: "sl-slider", type: "range", min: 0, max: 1000, value: 0, "aria-label": "Position" });
  const time = el("span", { class: "mono" }, "0:00");
  const draw = () => {
    const share = audio.duration ? audio.currentTime / audio.duration : 0;
    seek.value = share * 1000;
    seek.style.setProperty("--sl-slider-value", `${share * 100}%`);
    seek.setAttribute("aria-valuetext", clock(audio.currentTime));
    time.textContent = `${clock(audio.currentTime)} / ${clock(audio.duration)}`;
  };
  const state = () => {
    button.setAttribute("aria-label", audio.paused ? "Play" : "Pause");
    button.replaceChildren(icon(audio.paused ? "play" : "pause"));
  };
  seek.addEventListener("input", () => { audio.currentTime = (seek.value / 1000) * audio.duration; });
  for (const event of ["timeupdate", "ended"]) audio.addEventListener(event, draw);
  for (const event of ["play", "pause", "ended"]) audio.addEventListener(event, state);
  return el("div", { class: "player" }, button, seek, time);
}

function download(audio) {
  const link = el("a", { href: URL.createObjectURL(audio.file()), download: "reply.wav" });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

// ── The character: persona, attitude, voices ────────────────────────────────

const TRAITS = {
  warmth: ["Warmth", "Distant", "Reserved", "Natural", "Friendly", "Affectionate"],
  energy: ["Energy", "Very calm", "Relaxed", "Natural", "Lively", "Enthusiastic"],
  humour: ["Humour", "Never jokes", "Mostly serious", "Natural", "Jokes sometimes", "Playful"],
  directness: ["Directness", "Very gentle", "Soft", "Natural", "Plain", "Blunt"],
  formality: ["Formality", "Like a close friend", "Casual", "Natural", "Polite", "Very formal"],
};
const MOODS = {
  respond: "It answers the mood: tender with someone sad, calm with someone angry.",
  mirror: "It feels along: sad with someone sad, excited with someone excited.",
  steady: "It keeps the same composure, whatever the mood.",
};
const LABELS = { name: "name", persona: "description", length: "reply length", long_answers: "long answers", mood: "reaction to emotion",
  emotions: "tones", sounds: "sounds", stress: "stressed words", feel: "feeling first", quick: "quick start", delivery: "delivery", max_takes: "attempts", voices: "voices", samples: "samples" };
// Only for TTS_ENGINE=kitten. From its documentation. The other voices are named after what they sound like.
const CHARACTERS = {
  Bella: "female", Jasper: "male", Luna: "female", Bruno: "male", Rosie: "female", Hugo: "male", Kiki: "female",
  Leo: "male", Matthew: "exhausted mechanic, male", Elliot: "grieving, young, male", Willow: "hushed, young, female",
  Dolores: "southern, elderly, female", Victor: "controlled fury, older, male", Dante: "playful, smooth, young, male",
  Alfred: "tender, older, male", Saoirse: "joyful, Irish, female", Claire: "playful professional, female",
  Raven: "controlled fury, young, female", Marcus: "smooth radio DJ, male", Herbert: "wise elderly professor, male",
  Diana: "stern military officer, female", Laurence: "dramatic stage actor, male", Maeve: "cozy storyteller, female",
  Walter: "warm grandfather, male", Edith: "soft elderly grandmother, female", Miles: "gentle librarian, male",
  Grace: "soothing nurse, female", Reginald: "distinguished diplomat, elderly, male", Iris: "hushed museum guide, female",
  Frank: "gravelly war veteran, male", Serena: "gentle yoga instructor, female", Julian: "dreamy poet, male",
  Eleanor: "somber historian, female", Otis: "rumbling blues musician, male", Vincent: "hushed museum guide, male",
  Martha: "weathered radio journalist, female", Sable: "hushed conspirator, female", Victoria: "regal narrator, female",
};
const SAMPLES = {
  English: "Hi, nice to meet you. This is how I sound.", Italian: "Ciao, piacere di conoscerti. Questa è la mia voce.",
  Spanish: "Hola, es un placer conocerte. Así suena mi voz.", French: "Bonjour, je suis là pour vous. Voici ma voix.",
  German: "Hallo, schön dich kennenzulernen. So klingt meine Stimme.", Portuguese: "Olá, muito prazer. Esta é a minha voz.",
  Russian: "Привет, приятно познакомиться. Вот так звучит мой голос.", Dutch: "Hallo, leuk je te ontmoeten. Zo klinkt mijn stem.",
  Polish: "Cześć, miło cię poznać. Tak brzmi mój głos.",
};

// Said in these tones when trying out a voice.

let server = null; // what the service last told us
let draft = null;  // what the form shows

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const changed = () => (server ? Object.keys(draft).filter((k) => !same(draft[k], server.profile[k])) : []);

function set(field, value) {
  if (!draft) return; // still loading
  draft[field] = value;
  drawDraft();
}

function voiceName(name) {
  if (CHARACTERS[name]) return `${name} – ${CHARACTERS[name]}`;
  return name.replace(/(?<=[a-z])(?=[A-Z])/g, " ");
}

function buildForm() {
  const { options } = server;
  $("traits").replaceChildren(...Object.entries(TRAITS).map(([trait, [label]]) => el("div", { class: "trait" },
    el("div", { class: "trait__head" }, el("label", { class: "sl-field__label", for: trait }, label),
      el("span", { class: "trait__value", id: `${trait}-value` })),
    el("input", { class: "sl-slider", type: "range", id: trait, min: -2, max: 2, step: 1,
      oninput: (e) => set(trait, Number(e.target.value)) }))));

  $("emotions").replaceChildren(...options.emotions.filter((e) => e !== "mundane").map((emotion) =>
    el("button", { class: "sl-chip", type: "button", "data-value": emotion, onclick: () => {
      if (!draft) return;
      const on = new Set(draft.emotions);
      if (!on.delete(emotion)) on.add(emotion);
      set("emotions", options.emotions.filter((e) => on.has(e)));
    } }, capital(emotion))));

  // Higgs has the same voices for every language, so one choice is enough. Kitten has its own for each.
  const shared = Object.values(options.voices).every((names) => same(names, Object.values(options.voices)[0]));
  $("voice-row").hidden = $("samples-row").hidden = !shared;
  $("voice-per-language").hidden = shared;
  $("voice-all").replaceChildren(...(shared ? Object.values(options.voices)[0] : []).map((name) =>
    el("button", { class: "sl-segmented__item", type: "button", "data-value": name, onclick: () => {
      if (draft) set("voices", Object.fromEntries(Object.keys(draft.voices).map((l) => [l, name])));
    } }, name)));
  $("voice-samples").replaceChildren(...(shared ? ["joyful", "tender", "sad", "angry", "scared"] : []).map((tone) =>
    el("button", { class: "sl-btn sl-btn--ghost", type: "button",
      onclick: (e) => listen(e.currentTarget, language, tone, SENTENCES[language][tone]) }, capital(tone))));

  $("voice-list").replaceChildren(...Object.entries(options.voices).map(([language, names]) => {
    const id = `voice-${language}`;
    const option = (name) => el("option", { value: name }, voiceName(name));
    // A voice set through the environment or the API may be one we would not suggest.
    const list = [...new Set([server.profile.voices[language], server.defaults.voices[language], ...names])].sort();
    const people = list.filter((n) => CHARACTERS[n]);
    const others = list.filter((n) => !CHARACTERS[n]);
    const select = el("select", { class: "sl-field__input", id,
      onchange: (e) => set("voices", { ...draft.voices, [language]: e.target.value }) },
    ...(people.length && others.length
      ? [el("optgroup", { label: "People" }, ...people.map(option)), el("optgroup", { label: "Roles" }, ...others.map(option))]
      : list.map(option)));
    return el("div", { class: "voice" }, el("label", { class: "sl-field__label", for: id }, language),
      el("span", { class: "sl-field__control sl-select" }, select),
      el("button", { class: "sl-btn sl-btn--ghost", type: "button",
        onclick: (e) => listen(e.currentTarget, language) }, "Listen"));
  }));

  $("language").replaceChildren(el("option", { value: "" }, "Detect it"),
    ...Object.keys(options.voices).map((l) => el("option", { value: l }, l)));
  $("tone").replaceChildren(...options.emotions.map((e) => el("option", { value: e }, capital(e))));
  $("ready").replaceChildren(...Object.entries(TRIES).map(([tone, name]) =>
    el("button", { class: "sl-btn sl-btn--ghost sl-btn--sm", type: "button", "data-try": tone, onclick: () => sayReady(tone) }, name)),
    el("button", { class: "sl-btn sl-btn--ghost sl-btn--sm", type: "button", "data-try": "all", onclick: () => sayReady("all") }, "All ten"));
  drawMode();
}

function drawDraft() {
  for (const input of all("[data-field]")) {
    if (input.value !== draft[input.dataset.field]) input.value = draft[input.dataset.field];
  }
  for (const group of all("[data-choice]")) {
    for (const item of group.children) item.setAttribute("aria-pressed", item.dataset.value === draft[group.dataset.choice]);
  }
  for (const [trait, [, ...words]] of Object.entries(TRAITS)) {
    const word = words[draft[trait] + 2];
    $(trait).value = draft[trait];
    $(trait).style.setProperty("--sl-slider-value", `${(draft[trait] + 2) * 25}%`);
    $(trait).setAttribute("aria-valuetext", word);
    $(`${trait}-value`).textContent = word;
  }
  for (const chip of $("emotions").children) chip.setAttribute("aria-pressed", draft.emotions.includes(chip.dataset.value));
  for (const [language, voice] of Object.entries(draft.voices)) $(`voice-${language}`).value = voice;
  for (const item of $("voice-all").children) {
    item.setAttribute("aria-pressed", Object.values(draft.voices).every((v) => v === item.dataset.value));
  }
  $("mood-hint").textContent = MOODS[draft.mood];
  for (const box of all("[data-switch]")) box.checked = draft[box.dataset.switch];
  $("takes").value = draft.max_takes;
  $("prompt").textContent = server.prompt;
  $("reset").hidden = !server.saved;

  const fields = changed();
  $("savebar").hidden = !fields.length;
  const names = fields.map((f) => LABELS[f] ?? TRAITS[f][0].toLowerCase());
  $("changes").textContent = fields.length
    ? `Not saved yet: ${names.join(", ")}.${location.hash === "#test" ? " Tests ignore this until you save." : ""}` : "";
}

function take(data) {
  server = data;
  draft = structuredClone(data.profile);
  drawDraft();
}

async function busy(button, work) {
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  try {
    return await work();
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
  }
}

async function save() {
  const sent = structuredClone(draft);
  await busy($("save"), async () => {
    try {
      const data = await call("/v1/profile", { method: "PUT", json: sent });
      const edited = same(draft, sent) ? null : draft; // kept typing while it was saving
      take(data);
      if (edited) { draft = edited; drawDraft(); }
      toast("success", "Saved", "The next reply uses it.");
    } catch (error) {
      toast("danger", "Not saved", error.message);
    }
  });
}

async function reset() {
  await closeDialog($("reset-dialog"));
  try {
    take(await call("/v1/profile", { method: "DELETE" }));
    toast("success", "Defaults restored", "The next reply uses them.");
  } catch (error) {
    toast("danger", "Not restored", error.message);
  }
}

/** Play the selected voice, saved or not. */
async function listen(button, language, emotion = "joyful", text = SAMPLES[language]) {
  const label = (button.dataset.label ??= button.textContent);
  if (button.audio && !button.audio.paused) return button.audio.pause();
  await busy(button, async () => {
    button.textContent = "Wait";
    try {
      const data = await call("/v1/say?format=json", { method: "POST", json: {
        text, language, emotion,
        voice: draft.voices[language], delivery: draft.delivery, samples: draft.samples } });
      const audio = toAudio(data.audio_wav_base64);
      button.audio = audio;
      audio.addEventListener("play", () => { button.textContent = "Stop"; });
      audio.addEventListener("pause", () => { // also fires at the end
        button.textContent = label;
        URL.revokeObjectURL(audio.src);
      });
      await play(audio);
    } catch (error) {
      toast("danger", `${language} voice`, error.message);
    }
    if (button.textContent === "Wait") button.textContent = label;
  });
}

// ── Test ────────────────────────────────────────────────────────────────────

const MODES = {
  talk: { go: "Start talking", note: "Answers with the whole saved character: persona, attitude and voice. It answers in the same language and remembers the conversation." },
  type: { go: "Send", note: "Answers with the whole saved character: persona, attitude and voice. Ask for a story to hear a long one.", label: "Message", max: 2000 },
  read: { go: "Speak", note: "Says exactly what you write, or one of the sentences below, with the saved delivery. Persona and attitude choose the words of an answer, so they play no part here.", label: "Text", max: 6000 },
};
let mode = "talk";
let language = firstLanguage(); // for the whole page, and the previews under Voices
let detect = true;              // what someone says needs no language
let speaker = null;             // to try another voice than the saved one
let working = false;
let recorder = null;
let ear = null;      // listens all the time in a hands-free conversation
let held = null;     // what to play on with, when a pause turns out to have been a cough
let unsent = null;   // speech that the service had not taken in yet when its speaker went on talking
let replied = null;  // the sound of the last answer in this conversation, to know how much of it was heard
let hum = null;      // a sound while it thinks
let spoken = null;   // the language of this conversation
let stop = null;   // ends the running reply
let shown = null;  // the reply on the stage
let turns = [];
const newSession = () => `dashboard-${[...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("")}`;
let session = newSession();
const level = mountLevel($("level"));

/** The language chosen last time, or the browser's own. */
function firstLanguage() {
  let saved = null;
  try { saved = localStorage.getItem("language"); } catch { /* storage can be blocked */ }
  if (SENTENCES[saved]) return saved;
  const codes = { it: "Italian", es: "Spanish", fr: "French", de: "German", pt: "Portuguese", ru: "Russian", nl: "Dutch", pl: "Polish" };
  return codes[navigator.language.slice(0, 2)] ?? "English";
}

/** One of the sentences in this language, or all of them, each with its own tone. */
function readyText(which) {
  if (which !== "all") return SENTENCES[language][which];
  return Object.entries(SENTENCES[language]).map(([tone, text]) => `[${tone}] ${text}`).join("\n");
}

function sayReady(which) {
  $("words").value = readyText(which);
  if (which !== "all") $("tone").value = which;
  $("composer").requestSubmit();
}

function chooseLanguage(value) {
  if (mode === "talk") detect = !value;
  if (value) {
    // A ready sentence that was not changed follows the language.
    const which = [...Object.keys(TRIES), "all"].find((key) => readyText(key) === $("words").value);
    language = value;
    if (which) $("words").value = readyText(which);
    try { localStorage.setItem("language", value); } catch { /* storage can be blocked */ }
  }
  drawMode();
}

function drawMode() {
  const { go, note, label, max } = MODES[mode];
  const locked = working || Boolean(recorder ?? ear);
  for (const tab of $("mode").children) {
    const on = tab.dataset.value === mode;
    tab.setAttribute("aria-selected", on);
    tab.tabIndex = on ? 0 : -1;
    tab.disabled = locked;
  }
  $("composer").setAttribute("aria-labelledby", `tab-${mode}`);
  for (const part of all("[data-mode]", $("composer"))) part.hidden = !part.dataset.mode.split(" ").includes(mode);
  $("mode-note").textContent = note;
  $("go").textContent = ear ? "End the conversation" : recorder ? "Stop and send" : working ? "Stop" : mode === "talk" && $("free").checked ? "Start a conversation" : go;
  $("go").disabled = !server;
  $("recording").hidden = !recorder && !ear;
  $("free").disabled = locked;
  $("cut-in-row").hidden = !$("free").checked || mode !== "talk";
  drawEar();
  $("file-label").hidden = mode !== "talk" || locked;
  if (label) {
    $("words-label").textContent = label;
    $("words").maxLength = max;
    if ($("words").value.length > max) $("words").value = $("words").value.slice(0, max);
  }
  for (const button of $("ready").children) button.disabled = locked;
  const [first] = $("language").options;
  if (first) {
    first.hidden = first.disabled = mode !== "talk";
    $("language").value = mode === "talk" && detect ? "" : language;
    const names = server.options.voices[language];
    const saved = server.profile.voices[language];
    $("speaker").replaceChildren(...[...new Set([saved, ...names])].sort().map((name) =>
      el("option", { value: name }, name === saved ? `${voiceName(name)} (saved)` : voiceName(name))));
    $("speaker").value = names.includes(speaker) ? speaker : saved;
  }
}

function testError(message) {
  $("test-error").textContent = message ?? "";
  $("test-error").hidden = !message;
}

function drawIdle() {
  $("result").replaceChildren(el("p", { class: "sl-eyebrow" }, "Reply"),
    el("p", { class: "stage__words stage__words--idle" }, "The answer appears here, with its tone and how long each step took."));
}

/** What the model wrote, and what the voice got: to see which tags the model missed or the service removed. */
function drawRaw(written, made) {
  $("raw").hidden = !made.length && written == null;
  $("raw-llm").textContent = written ?? "Not complete: the reply was stopped early.";
  $("raw-voice").replaceChildren(...(made.length ? made.flatMap((p) => [el("span", { class: "raw__tone" }, `Tone used: ${p.emotion}`), p.sent])
    : ["Nothing."]));
}

function drawTurns() {
  $("earlier").hidden = !turns.length;
  $("turns").replaceChildren(...turns.map((t) => el("li", { class: "turn" }, el("p", {}, t.said),
    el("p", {}, t.parts.slice(0, t.cut).join(" ") + (t.cut ? " …" : ""), el("span", { class: "sl-tag" }, capital(t.emotion))))));
}

/** Returns whether the service took the request in. With `quiet`, speech without words changes nothing on the page. */
async function run(path, options, voice = null, quiet = false) {
  if (working) return;
  working = true;
  stop = new AbortController();
  testError();
  const before = { shown, stage: [...$("result").childNodes] };
  shown?.pause();
  drawRaw(null, []);
  drawMode();
  const panel = $("composer");
  panel.dataset.slFxLive = "busy";
  panel.setAttribute("aria-busy", "true");
  const since = performance.now();
  const time = el("span", { class: "mono", "aria-hidden": "true" }, "0:00");
  const doing = { talk: "Listening, thinking, speaking", type: "Thinking, speaking", read: "Speaking" }[mode];
  $("result").replaceChildren(el("p", { class: "sl-eyebrow" }, "Working"),
    el("p", { class: "stage__words stage__words--idle" }, `${doing} `, time));
  const tick = setInterval(() => { time.textContent = clock((performance.now() - since) / 1000); }, 500);

  const audio = new Passages();
  shown = audio;
  const made = [];
  const words = el("div", { class: "passages" });
  const facts = el("p", { class: "stage__facts" }, "Still writing and speaking the rest.");
  const { voices, delivery } = server.profile;
  let start = null;
  let end = null;
  let written = null;
  hum = null;
  audio.addEventListener("timeupdate", () => {
    [...words.children].forEach((row, i) => row.toggleAttribute("data-now", i === audio.current));
  });
  const add = (passage) => {
    const at = made.push(passage) - 1;
    if (!at) {
      $("result").replaceChildren(
        el("p", { class: "sl-eyebrow" }, `${start.language} · ${voiceName(voice ?? voices[start.language])} · ${delivery === "stable" ? "steady" : delivery}`),
        ...(start.input ? [el("p", { class: "stage__heard" }, heard(start.input))] : []), player(audio), words, facts);
    }
    words.append(el("button", { class: "passage", type: "button", title: "Play from here", onclick: () => audio.jump(at) },
      el("span", { class: "passage__tone" }, capital(passage.emotion), passage.sound ? ` · ${passage.sound}` : ""), passage.text));
    audio.add(passage.audio_wav_base64);
    if (at) return;
    const go = () => { if (ear?.talking) held = audio; else audio.play(); };
    if (hum && !hum.ended && !hum.error && !hum.paused) hum.addEventListener("ended", go, { once: true });
    else go();
  };
  try {
    const response = await call(path, { ...options, raw: true, signal: stop.signal });
    for await (const event of lines(response)) {
      if (event.type === "start") {
        start = event;
        if (mode === "talk") spoken = event.language;
        before.shown?.release();
        if (mode !== "read") replied = audio;
      }
      else if (event.type === "passage") add(event);
      else if (event.type === "filler") {
        if (ear?.talking) continue;
        playing?.pause();
        hum = new Audio(URL.createObjectURL(new Blob([toBytes(event.audio_wav_base64)], { type: "audio/wav" })));
        hum.addEventListener("ended", () => URL.revokeObjectURL(hum.src), { once: true });
        hum.play().catch(() => {});
      }
      else if (event.type === "debug") written = event.llm;
      else if (event.type === "error") throw new Error(event.detail);
      else end = event;
    }
    if (!end) throw new Error("The service stopped before the reply was complete.");
  } catch (error) {
    if (quiet && !start && error.status === 422) {
      shown = before.shown;
      $("result").replaceChildren(...before.stage);
      if (shown) shown.volume = 1;
      if (shown?.unfinished) shown.play();
    } else if (error.name !== "AbortError") testError(error instanceof TypeError ? "The connection to the service was lost." : error.message);
  } finally {
    clearInterval(tick);
    if (stop.signal.aborted) {
      hum?.pause();
      audio.pause();
    }
    audio.finish();
    if (made.length) {
      const { first, filler, ...steps } = end?.seconds ?? {};
      const parts = Object.entries(steps).filter(([, s]) => s >= 0.05).map(([k, s]) => `${k} ${seconds(s)} s`);
      const matches = made.map((p) => p.word_match).filter((m) => m != null);
      facts.replaceChildren(...(end ? [`${filler ? `thinking sound after ${seconds(filler)} s · answer` : "first sound"} after ${seconds(first)} s · ${parts.join(" · ")}`, el("br")] : ["Stopped early.", el("br")]),
        `attempts up to ${Math.max(...made.map((p) => p.takes))} · ${matches.length ? `words heard back at least ${Math.round(Math.min(...matches) * 100)}%` : "not heard back, to be quick"} · `,
        el("button", { class: "sl-link", type: "button", onclick: () => download(audio) }, "Download"));
      if (start.input) {
        turns.unshift({ said: start.input.text, parts: made.map((p) => p.text), sound: audio, emotion: made[0].emotion });
        drawTurns();
      }
    } else if (shown === audio) drawIdle();
    if (mode !== "read") drawRaw(written, made);
    working = false;
    delete panel.dataset.slFxLive;
    panel.removeAttribute("aria-busy");
    drawMode();
    refresh();
  }
  return Boolean(start);
}

function heard(input) {
  const hints = [...input.emotions, ...input.delivery, ...input.sounds];
  return `${mode === "talk" ? "It heard" : "You wrote"}: ${input.text}${hints.length ? ` (${hints.join(", ").replaceAll("_", " ")})` : ""}`;
}

function converse(audio, quiet = false) {
  const heard = replied && { "X-Heard": String(replied.heard) };
  return run(`/v1/converse?format=stream&debug=true${detect ? "" : `&language=${language}`}`,
    { method: "POST", body: audio, headers: { "X-Session-Id": session, ...heard } }, null, quiet);
}

// ── Talking hands-free ──────────────────────────────────────────────────────

const speaking = () => Boolean((playing && !playing.paused) || (hum && !hum.paused && !hum.ended));

function drawEar() {
  if (!ear) return;
  $("recorded").textContent = ear.talking ? "You are talking" : speaking() ? ($("cut-in").checked ? "Speaking. Talk to interrupt" : "Speaking")
    : working ? "Thinking" : "Listening";
}

/** The end of the answer that someone talked over. */
function cutOff() {
  const last = turns[0];
  if (!last || last.sound !== replied || replied.heard >= last.parts.length) return;
  last.cut = replied.heard;
  if (!last.cut) turns.shift(); // then it was no answer yet, and both questions are one
  drawTurns();
}

// What people say to show that they are listening, in all nine languages. It is no reason to stop.
const MURMUR = new RegExp(`^(?:(?:m+|h+m+|m+h+m*|uh+ ?huh|a+h+|o+h+|e+h+|aha|ok|okay|okej|wow|yes|yeah|yep|right|sure|s[iìí]|certo|claro|vale|oui|ouais|ja|genau|sim|pois|да|ага|угу|так|tak|no tak|м+|хм+|ach so|d.accord)(?: |$))+$`, "iu");

/** Goes on with what was playing when someone made a sound. */
function goOn() {
  if (held) {
    held.volume = 1;
    if (held.paused) held.play();
  }
  held = null;
}

/** Whether a short sound during the reply was only a "mhm", or nothing at all. */
async function onlyMurmur(sound) {
  const left = held.duration - held.currentTime;
  try {
    const { text } = await call(`/v1/listen?language=${detect ? spoken : language}`, { method: "POST", body: toWav(sound, ear.rate) });
    if (!working && left < 2.5) return false; // at the very end a "yes" is an answer
    return MURMUR.test(text.replace(/[^\p{L}' ]+/gu, " ").replace(/ +/g, " ").trim());
  } catch (error) {
    return error.status === 422;
  }
}

let sure = false; // whether they are talking for longer than a murmur
async function turn(event, sound) {
  if (event === "start") {
    sure = false;
    if (speaking()) held = playing && !playing.paused ? playing : hum;
    if (held) held.volume = 0.25;
  } else if (event === "sure") {
    sure = true;
    held?.pause();
    if (working) stop.abort(); // no use making the rest
  } else if (event === "noise") goOn();
  else if (event === "end") {
    const mine = ear;
    if (!sure && held && !held.paused) {
      const unsure = held;
      const hush = setTimeout(() => unsure.pause(), 600); // talking on over someone is worse than a short silence
      const murmur = await onlyMurmur(sound);
      clearTimeout(hush);
      if (ear !== mine) return;
      if (ear.talking) { // they went on: both belong together
        if (!murmur) unsent = sound;
        return;
      }
      if (murmur) {
        goOn();
        return drawEar();
      }
      held.pause();
    }
    if (working) stop.abort();
    while (working) await new Promise((resolve) => setTimeout(resolve, 20));
    if (ear !== mine) return;
    cutOff();
    const all = unsent ? join([unsent, sound]) : sound;
    unsent = all;
    held = null;
    const done = await converse(toWav(all, ear.rate), true);
    if (done || !stop.signal.aborted) unsent = null;
  }
  drawEar();
}

async function openEar(stream) {
  unsent = held = null;
  try {
    ear = await Ear.open(stream, { longest: server.options.max_audio_seconds - 2, guarded: speaking,
      deaf: () => !$("cut-in").checked && (speaking() || working), on: turn, level: (v) => { level.set(v); drawEar(); } });
  } catch {
    stream.getTracks().forEach((track) => track.stop());
    testError("This browser cannot listen all the time. Turn off hands-free.");
  }
  $("go").disabled = false;
  drawMode();
}

function hangUp() {
  ear.close();
  ear = null;
  level.set(0);
  $("recorded").textContent = "0:00";
  if (working) stop.abort();
  hum?.pause();
  playing?.pause();
  drawMode();
}

async function record() {
  testError();
  if (!navigator.mediaDevices?.getUserMedia) {
    return testError("Browsers only allow the microphone on this PC's own address or over HTTPS. Use a recording instead.");
  }
  playing?.pause();
  $("go").disabled = true;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (error) {
    $("go").disabled = false;
    return testError(error.name === "NotAllowedError" ? "The microphone is blocked. Allow it in the browser's address bar."
      : "No microphone could be opened. Use a recording instead.");
  }
  if ($("free").checked) return openEar(stream);
  const chunks = [];
  const context = new AudioContext();
  const meter = context.createAnalyser();
  context.createMediaStreamSource(stream).connect(meter);
  const wave = new Float32Array(meter.fftSize);
  const since = performance.now();
  const limit = server.options.max_audio_seconds - 1;
  recorder = new MediaRecorder(stream);
  const tick = setInterval(() => {
    meter.getFloatTimeDomainData(wave);
    level.set(Math.min(1, Math.sqrt(wave.reduce((sum, v) => sum + v * v, 0) / wave.length) * 6));
    const passed = (performance.now() - since) / 1000;
    $("recorded").textContent = clock(passed);
    if (passed >= limit && recorder?.state === "recording") recorder.stop();
  }, 80);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => {
    const type = recorder.mimeType;
    clearInterval(tick);
    level.set(0);
    $("recorded").textContent = "0:00";
    stream.getTracks().forEach((track) => track.stop());
    context.close();
    recorder = null;
    converse(new Blob(chunks, { type }));
  };
  recorder.start();
  drawMode();
}

function submit(event) {
  event.preventDefault();
  if (ear) return hangUp();
  if (working) return stop.abort();
  if (mode === "talk") {
    if (!recorder) record();
    else if (recorder.state === "recording") recorder.stop();
    return;
  }
  const text = $("words").value.trim();
  if (!text) {
    testError("Write something first.");
    $("words").focus();
    return;
  }
  if (mode === "type") run("/v1/reply?format=stream&debug=true", { method: "POST", json: { text, language }, headers: { "X-Session-Id": session } });
  else run("/v1/say?format=stream", { method: "POST", json: { text, language, emotion: $("tone").value, voice: $("speaker").value } }, $("speaker").value);
}

async function forget() {
  const old = session;
  session = newSession();
  turns = [];
  replied = null;
  playing?.pause();
  drawTurns();
  drawIdle();
  await call("/v1/session", { method: "DELETE", headers: { "X-Session-Id": old } }).catch(() => {}); // it may have expired
}

// ── Status ──────────────────────────────────────────────────────────────────

const BADGE = { ok: ["success", "Healthy"], warn: ["warning", "Warning"], fail: ["danger", "Problem"] };
const KINDS = { converse: "Speech", listen: "Listening only", reply: "Text", say: "Voice only", check: "Full check" };

const badge = (state, text) => el("span", { class: `sl-badge sl-badge--${BADGE[state][0]}` }, text ?? BADGE[state][1]);

function duration(total) {
  const minutes = Math.floor(total / 60);
  if (minutes < 1) return "less than a minute";
  if (minutes < 60) return `${minutes} min`;
  if (minutes < 1440) return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
  return `${Math.floor(minutes / 1440)} d ${Math.floor(minutes / 60) % 24} h`;
}

function drawState(state, text) {
  const next = badge(state, text);
  next.id = "state";
  if (!$("state").isEqualNode(next)) $("state").replaceWith(next);
}

function drawVerdict(text) { // only when it changes, so it is not read out on every refresh
  if ($("verdict").textContent !== text) $("verdict").textContent = text;
}

function drawStatus(s) {
  drawState(s.state);
  if ($("view-status").hidden) return;
  const worst = s.checks.find((c) => c.state === s.state);
  drawVerdict(s.state === "ok" ? "Everything is running." : s.state === "fail"
    ? `Problem: ${worst.name.toLowerCase()}` : `Running, but check: ${worst.name.toLowerCase()}`);
  $("verdict-meta").textContent = `Version ${s.version} · up ${duration(s.now - s.started)}`;
  $("checks").replaceChildren(...s.checks.map((c) => el("div", {}, el("dt", {}, c.name), el("dd", {}, badge(c.state)),
    el("dd", { class: "detail" }, c.detail))));

  const { totals, gpu } = s;
  const figure = (value, label, ...more) => el("div", { class: "sl-stat" }, el("span", { class: "sl-stat__value" }, String(value)),
    el("span", { class: "sl-stat__label" }, label), ...more);
  const gb = (bytes) => (bytes / 2 ** 30).toFixed(1);
  const share = gpu ? Math.round((1 - gpu.free / gpu.total) * 100) : 0;
  const steps = Object.entries(totals.median_steps).map(([k, v]) => `${k} ${seconds(v)}`).join(" · ");
  $("figures").replaceChildren(
    figure(totals.median_seconds == null ? "–" : `${seconds(totals.median_seconds)} s`, "Typical reply", el("p", {}, steps || "No replies yet")),
    figure(totals.answered, "Answered", el("p", {}, `${totals.failed} failed · ${totals.refused} refused · ${totals.busy} turned away`)),
    figure(s.conversations, "Conversations", el("p", {}, "Remembered right now")),
    gpu ? figure(`${gb(gpu.total - gpu.free)} GB`, "GPU memory used",
      el("div", { class: "sl-progress", role: "progressbar", "aria-label": "GPU memory used", "aria-valuemin": 0, "aria-valuemax": 100,
        "aria-valuenow": share, style: `--sl-progress: ${share}%` }, el("span", { class: "sl-progress__bar" })),
      el("p", {}, `of ${gb(gpu.total)} GB · speech holds ${gb(gpu.speech)}`)) : figure("–", "GPU memory used", el("p", {}, "Only measured on NVIDIA GPUs")));

  const models = { Listening: s.models.listen, Thinking: s.models.think ?? "None", Speaking: s.models.speak, "Model server": s.llm_server };
  $("models").replaceChildren(...Object.entries(models).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));

  $("recent").replaceChildren(...(s.recent.length ? s.recent.map((r) => el("tr", {},
    el("td", {}, new Date(r.at * 1000).toLocaleTimeString()), el("td", {}, KINDS[r.kind] ?? r.kind),
    el("td", {}, r.status < 400 ? "OK" : `${r.status}: ${r.error ?? "failed"}`),
    el("td", {}, r.language ?? "–"), el("td", {}, r.emotion ? capital(r.emotion) : "–"), el("td", {}, String(r.takes ?? "–")),
    ...["listen", "think", "speak", "first"].map((k) => el("td", {}, seconds(r.seconds[k]))), el("td", {}, seconds(r.total))))
    : [el("tr", {}, el("td", { colspan: 11 }, "Nothing yet. Try the Test section."))]));
}

let timer = null;
let latest = 0;
async function refresh() {
  clearTimeout(timer);
  const mine = ++latest;
  try {
    const status = await call("/v1/status");
    if (mine === latest) drawStatus(status);
  } catch (error) {
    if (mine !== latest) return;
    drawState("fail", "Offline");
    drawVerdict("The status could not be read.");
    $("verdict-meta").textContent = error.message;
    $("checks").replaceChildren();
    $("figures").replaceChildren();
  }
  if (mine === latest && !document.hidden) timer = setTimeout(refresh, $("view-status").hidden ? 20000 : 5000);
}

async function fullCheck() {
  $("steps").hidden = true;
  $("full-note").textContent = "Running…";
  await busy($("full-check"), async () => {
    try {
      const { ok, steps } = await call("/v1/check", { method: "POST" });
      $("full-note").textContent = ok ? "Every step works." : "Not every step works.";
      $("steps").replaceChildren(...steps.map((s) => el("li", {}, el("span", {}, capital(s.name)),
        el("span", {}, s.ok ? "Works" : "Failed"), el("span", { class: "detail" }, s.detail),
        el("span", { class: "mono" }, s.seconds == null ? "" : `${seconds(s.seconds)} s`))));
      $("steps").hidden = false;
    } catch (error) {
      $("full-note").textContent = error.message;
    }
  });
  refresh();
}

// ── Getting around ──────────────────────────────────────────────────────────

function show() {
  const name = location.hash.slice(1); // not the section's id, or the browser would scroll to it
  const views = all(".view");
  const view = views.find((v) => v.id === `view-${name}`) ?? views[0];
  const moved = view.hidden;
  for (const v of views) v.hidden = v !== view;
  for (const link of all(".sl-nav__item")) {
    if (`view-${link.hash.slice(1)}` === view.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (moved) {
    scrollTo(0, 0);
    if (name) view.querySelector("h1").focus({ preventScroll: true });
  }
  if (draft) drawDraft();
  activity.toggle(!$("view-activity").hidden && !document.hidden);
  refresh();
}

function drawTheme() {
  for (const item of $("theme").children) item.setAttribute("aria-pressed", item.dataset.value === document.documentElement.dataset.slTheme);
}

for (const input of all("[data-field]")) input.addEventListener("input", () => set(input.dataset.field, input.value));
for (const group of all("[data-choice]")) {
  group.addEventListener("click", (e) => { if (e.target.dataset.value) set(group.dataset.choice, e.target.dataset.value); });
}
for (const box of all("[data-switch]")) box.addEventListener("change", () => set(box.dataset.switch, box.checked));
$("takes").addEventListener("change", (e) => set("max_takes", Number(e.target.value)));
$("prompt-toggle").addEventListener("click", (e) => toggleDisclosure(e.currentTarget));
$("save").addEventListener("click", save);
$("discard").addEventListener("click", () => take(server));
$("reset").addEventListener("click", () => openDialog($("reset-dialog")));
$("reset-confirm").addEventListener("click", reset);
for (const button of all("[data-close]")) button.addEventListener("click", () => closeDialog(button.closest("dialog")));
$("key-dialog").addEventListener("cancel", (e) => e.preventDefault()); // nothing works without the key
$("mode").addEventListener("click", (e) => {
  if (!e.target.dataset.value || working || recorder || ear) return;
  mode = e.target.dataset.value;
  if (mode === "read") drawRaw(null, []);
  testError();
  drawMode();
});
$("mode").addEventListener("keydown", (e) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  const tabs = [...$("mode").children];
  const next = tabs[(tabs.indexOf(e.target) + step + tabs.length) % tabs.length];
  next.click();
  next.focus();
});
$("language").addEventListener("change", (e) => chooseLanguage(e.target.value));
$("speaker").addEventListener("change", (e) => { speaker = e.target.value; });
$("composer").addEventListener("submit", submit);
for (const [id, usual] of [["free", "off"], ["cut-in", "on"]]) {
  try { $(id).checked = (localStorage.getItem(id) ?? usual) === "on"; } catch { $(id).checked = usual === "on"; }
  $(id).addEventListener("change", () => {
    try { localStorage.setItem(id, $(id).checked ? "on" : "off"); } catch { /* storage can be blocked */ }
    drawMode();
  });
}
$("file").addEventListener("change", (e) => {
  const [file] = e.target.files;
  e.target.value = "";
  if (file) converse(file);
});
$("forget").addEventListener("click", forget);
$("full-check").addEventListener("click", fullCheck);
$("theme").addEventListener("click", (e) => {
  if (!e.target.dataset.value) return;
  document.documentElement.dataset.slTheme = e.target.dataset.value;
  try { localStorage.setItem("theme", e.target.dataset.value); } catch { /* storage can be blocked */ }
  drawTheme();
});
addEventListener("hashchange", show);
addEventListener("beforeunload", (e) => { if (changed().length) e.preventDefault(); });
document.addEventListener("visibilitychange", () => {
  activity.toggle(!$("view-activity").hidden && !document.hidden); // nothing to see in a hidden tab
  if (!document.hidden) refresh();
});

async function start() {
  try {
    server = await call("/v1/profile");
    buildForm();
    take(server);
  } catch (error) {
    server = null;
    toast("danger", "Could not load the settings", error.message);
    setTimeout(start, 10000);
  }
}

const activity = new ActivityView({ call, lines, el, root: $("view-activity") });

drawTheme();
drawMode();
drawIdle();
show();
mount();
start();
