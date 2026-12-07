/* @sondalab/ui-kit — motion.js
   The kit's motion: the 2px dither dissolve (design elevation, 2026-11-27).
   An element enters or leaves through the 8x8 Bayer matrix of dither-core.js
   on the 2px CONTROL_CELL_PX: level k of 64 shows the cells whose threshold
   is below k/64, so the element fills in (or empties out) one cell of every
   tile at a time, while it moves a short way. Blur is never transition
   material, and nothing here fades opacity.

   One eased progress drives both the mask level and the move. Duration,
   curve and distance are read from the kit's tokens on every frame through
   getComputedStyle, so a theme or a reduced-motion change mid-flight is
   followed; nothing is copied into this file.

   The mask is ONE tile, 8x8 cells (16px), precomputed once for all 65
   levels as crispEdges SVG data URIs, repeated over the element with
   mask-clip: no-clip, so the element's shadow dissolves with it. The SVG
   draws its cells with no fill colour (opaque by default): the mask reads
   alpha only, and no colour literal lives here.

   The module is optional: every component works without it, with no motion.
   Under prefers-reduced-motion the element lands in its final state at once
   and no mask is applied. */

import { bayerAt, CONTROL_CELL_PX, rampFrame } from './dither-core.js';

/** Cells per tile side: the Bayer matrix is 8x8. */
export const TILE_CELLS = 8;

/** Mask levels above 0: level k shows k of the 64 cells of a tile. */
export const LEVELS = TILE_CELLS * TILE_CELLS;

const TILE_PX = TILE_CELLS * CONTROL_CELL_PX;

/**
 * The cells, as [column, row], that level `k` (0..64) shows on one tile:
 * exactly those where bayerAt(i, j) < k / 64.
 */
export function levelCells(k) {
  const out = [];
  for (let j = 0; j < TILE_CELLS; j++) {
    for (let i = 0; i < TILE_CELLS; i++) if (bayerAt(i, j) < k / LEVELS) out.push([i, j]);
  }
  return out;
}

function tileSvg(k) {
  const c = CONTROL_CELL_PX;
  const rects = levelCells(k).map(([i, j]) => `<rect x='${i * c}' y='${j * c}' width='${c}' height='${c}'/>`).join('');
  return `<svg xmlns='http://www.w3.org/2000/svg' width='${TILE_PX}' height='${TILE_PX}' shape-rendering='crispEdges'>${rects}</svg>`;
}

/** The 65 mask tiles, level 0 (no cell) to 64 (every cell), as CSS url() values. */
export const MASKS = Object.freeze(
  Array.from({ length: LEVELS + 1 }, (_, k) => `url("data:image/svg+xml,${encodeURIComponent(tileSvg(k))}")`),
);

/* ── recipes ──────────────────────────────────────────────────────────────
   Each recipe names the tokens it reads. `axis` and `sign` place the hidden
   end of the move: +y is below the resting place (the element rises in and
   sinks out), -y above it (it drops in from its trigger). `follow` (the
   segmented control) makes the move follow `direction`: the old item leaves
   toward the new one and the new one arrives travelling the same way. */
const FAST = '--sl-motion-fast';
const MID = '--sl-motion-mid';
const SLOW = '--sl-motion-slow';
const ENTER = '--sl-motion-enter';
const EASE = '--sl-motion-ease';
const SM = '--sl-motion-shift-sm';
const MD = '--sl-motion-shift-md';
const STAGGER = '--sl-motion-stagger';

export const RECIPES = Object.freeze({
  dialog: Object.freeze({ in: [MID, ENTER], out: [MID, EASE], shift: MD, axis: 'y', sign: 1 }),
  toast: Object.freeze({ in: [MID, ENTER], out: [MID, EASE], shift: MD, axis: 'y', sign: 1 }),
  tooltip: Object.freeze({ in: [MID, ENTER], out: [FAST, EASE], shift: SM, axis: 'y', sign: 1 }),
  segmented: Object.freeze({ in: [MID, EASE], out: [MID, EASE], shift: SM, axis: 'x', sign: 1, follow: true }),
  disclosure: Object.freeze({ in: [MID, ENTER], out: [FAST, EASE], shift: SM, axis: 'y', sign: -1 }),
  skeleton: Object.freeze({ in: [SLOW, EASE], out: [SLOW, EASE], shift: SM, axis: 'y', sign: 1, stagger: STAGGER }),
});

/** The in-place content swap: fast both ways and no move, so a counter or an
 *  icon changes where it stands. It is not one of RECIPES: swapContent drives it. */
export const SWAP = Object.freeze({ in: [FAST, EASE], out: [FAST, EASE] });

/* ── token reading ────────────────────────────────────────────────────── */

function token(view, el, name) {
  const gcs = view.getComputedStyle || globalThis.getComputedStyle;
  if (typeof gcs !== 'function') return '';
  try {
    return String(gcs.call(view, el).getPropertyValue(name) || '').trim();
  } catch {
    return '';
  }
}

/** A CSS <time> or <length> in ms or px; anything unparsable is 0. */
function num(v) {
  const m = /^(-?[\d.]+)(ms|s|px)?$/.exec(v);
  if (!m) return 0;
  const n = parseFloat(m[1]);
  if (!Number.isFinite(n)) return 0;
  return m[2] === 's' ? n * 1000 : n;
}

const KEYWORDS = {
  linear: null,
  ease: [0.25, 0.1, 0.25, 1],
  'ease-in': [0.42, 0, 1, 1],
  'ease-out': [0, 0, 0.58, 1],
  'ease-in-out': [0.42, 0, 0.58, 1],
};

/** An easing function for a CSS cubic-bezier() or keyword; anything else is linear. */
function easing(v) {
  const m = /^cubic-bezier\(([^)]*)\)$/.exec(v);
  const p = m ? m[1].split(',').map((s) => parseFloat(s)) : KEYWORDS[v];
  if (!p || p.length !== 4 || p.some((n) => !Number.isFinite(n))) return (t) => t;
  return bezier(p[0], p[1], p[2], p[3]);
}

function bezier(x1, y1, x2, y2) {
  const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
  const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
  const sx = (u) => ((ax * u + bx) * u + cx) * u;
  const sy = (u) => ((ay * u + by) * u + cy) * u;
  const dx = (u) => (3 * ax * u + 2 * bx) * u + cx;
  return (x) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let u = x;
    for (let n = 0; n < 8; n++) {
      const e = sx(u) - x;
      if (Math.abs(e) < 1e-6) return sy(u);
      const d = dx(u);
      if (Math.abs(d) < 1e-6) break;
      u -= e / d;
    }
    let lo = 0, hi = 1;
    u = x;
    for (let n = 0; n < 30; n++) {
      const e = sx(u) - x;
      if (Math.abs(e) < 1e-6) break;
      if (e > 0) hi = u; else lo = u;
      u = (lo + hi) / 2;
    }
    return sy(u);
  };
}

/* ── the runtime ──────────────────────────────────────────────────────── */

/** The inline style properties the dissolve writes, restored when it ends. */
const PROPS = [
  'maskImage', 'webkitMaskImage', 'maskSize', 'webkitMaskSize', 'maskRepeat', 'webkitMaskRepeat',
  'maskClip', 'webkitMaskClip', 'translate', 'transition',
];

const running = new WeakMap();

function reducedMotion(view) {
  const mm = view.matchMedia || globalThis.matchMedia;
  if (typeof mm !== 'function') return false;
  try {
    return !!mm.call(view, '(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

function run(el, name, phase, opts = {}) {
  const recipe = RECIPES[name];
  if (!recipe) return Promise.reject(new TypeError(`motion.js: unknown recipe "${name}"`));
  return play(el, recipe, phase, opts);
}

/* `from` (0..1, optional) is the share of the element shown when the run
   starts; by default the hidden end for 'in' and the full element for 'out'.
   The duration shrinks with the distance left, so the speed stays the same. */
function play(el, recipe, phase, opts = {}, from) {
  if (!el || !el.style) return Promise.reject(new TypeError('motion.js: an element is required'));

  running.get(el)?.cancel();

  const view = el.ownerDocument?.defaultView || globalThis;
  const raf = view.requestAnimationFrame || globalThis.requestAnimationFrame;
  const caf = view.cancelAnimationFrame || globalThis.cancelAnimationFrame;
  const [durVar, easeVar] = recipe[phase];
  // No duration (kit CSS absent, or a zeroed token) lands at once, like reduced
  // motion, before any mask is applied, so the element never blinks blank.
  if (reducedMotion(view) || el.isConnected === false || typeof raf !== 'function' || !(num(token(view, el, durVar)) > 0)) {
    return Promise.resolve(true);
  }

  const style = el.style;
  const saved = PROPS.map((p) => [p, style[p]]);
  const restore = () => {
    for (const [p, v] of saved) style[p] = v == null ? '' : v;
  };

  const dir = recipe.follow ? (Number(opts.direction) < 0 ? -1 : 1) : 1;
  // The hidden end of the move: where the element starts (in) or ends (out).
  const hiddenSign = recipe.sign * dir * (recipe.follow && phase === 'in' ? -1 : 1);
  const delay = recipe.stagger ? Math.max(0, Number(opts.index) || 0) * num(token(view, el, recipe.stagger)) : 0;

  const end = phase === 'in' ? 1 : 0;
  const begin = Number.isFinite(from) ? Math.min(1, Math.max(0, from)) : 1 - end;
  const span = Math.abs(end - begin);

  let level = -1;
  const apply = (eased) => {
    // A curve that overshoots (a consumer's spring) must not index past the 65 masks.
    const shown = Math.min(1, Math.max(0, begin + (end - begin) * eased));
    const k = Math.round(shown * LEVELS);
    if (k !== level) {
      level = k;
      style.maskImage = MASKS[k];
      style.webkitMaskImage = MASKS[k];
    }
    // A recipe with no shift (the swap) never moves.
    if (!recipe.shift) return;
    const off = (1 - shown) * hiddenSign * num(token(view, el, recipe.shift));
    style.translate = recipe.axis === 'x' ? `${off}px 0` : `0 ${off}px`;
  };

  // The kit's own CSS transitions (the dialog's and toast's opacity and
  // translate) would restart on every inline write and fade under the mask;
  // the dissolve owns the element while it runs.
  style.transition = 'none';
  const tile = `${TILE_PX}px ${TILE_PX}px`;
  style.maskSize = tile;
  style.webkitMaskSize = tile;
  style.maskRepeat = 'repeat';
  style.webkitMaskRepeat = 'repeat';
  style.maskClip = 'no-clip';
  style.webkitMaskClip = 'no-clip';
  apply(0);

  return new Promise((resolve) => {
    let frame = 0;
    let start = null;
    const finish = (done) => {
      if (running.get(el) === entry) running.delete(el);
      restore();
      resolve(done);
    };
    const entry = {
      /** The mask level on screen (0..64), read by a swap that takes over. */
      get level() {
        return level;
      },
      cancel() {
        if (typeof caf === 'function') caf.call(view, frame);
        finish(false);
      },
    };
    running.set(el, entry);

    const tick = (ts) => {
      if (running.get(el) !== entry) return;
      if (el.isConnected === false || reducedMotion(view)) return finish(true);
      const now = Number.isFinite(ts) ? ts : (view.performance || globalThis.performance).now();
      if (start === null) start = now;
      const elapsed = now - start - delay;
      if (elapsed < 0) {
        frame = raf.call(view, tick);
        return;
      }
      const dur = num(token(view, el, durVar)) * span;
      const p = dur > 0 ? Math.min(1, elapsed / dur) : 1;
      if (p >= 1) return finish(true);
      apply(easing(token(view, el, easeVar))(p));
      frame = raf.call(view, tick);
    };
    frame = raf.call(view, tick);
  });
}

/**
 * Dissolve `el` in with a recipe. Resolves true when it has landed, false
 * when a later dissolveIn/dissolveOut on the same element cancelled it. Either
 * way no mask or move is left on the element.
 */
export function dissolveIn(el, recipe, opts) {
  return run(el, recipe, 'in', opts);
}

/**
 * Dissolve `el` out with a recipe. Resolves true at the end, false when
 * cancelled. The mask is removed when it resolves, so hide or remove the
 * element in the same task (straight after the await) to keep it from
 * showing again.
 */
export function dissolveOut(el, recipe, opts) {
  return run(el, recipe, 'out', opts);
}

/* ── overlay helpers ──────────────────────────────────────────────────────
   Open and close a dialog, toast or tooltip through its recipe. Open shows
   the element in the same task, then dissolves it in; close dissolves it out,
   then hides it in the same task as the resolution, so it never shows again
   unmasked. A later helper (or dissolve) on the same element cancels the
   earlier one, which resolves false and leaves the state to the later call.
   Under reduced motion or a zero duration token the change is immediate. The
   helpers are optional: without them the kit's CSS fade stays the fallback. */

function showDialog(el) {
  if (el.open) return;
  if (typeof el.showModal === 'function') el.showModal();
  else el.open = true;
}

function hideDialog(el) {
  if (!el.open) return;
  if (typeof el.close === 'function') el.close();
  else el.open = false;
}

function showHidden(el) {
  el.hidden = false;
}

function hideHidden(el) {
  el.hidden = true;
}

function opener(recipe, show) {
  return (el) => {
    if (!el || !el.style) return Promise.reject(new TypeError('motion.js: an element is required'));
    show(el);
    return dissolveIn(el, recipe);
  };
}

function closer(recipe, hide) {
  return async (el) => {
    if (!el || !el.style) throw new TypeError('motion.js: an element is required');
    const done = await dissolveOut(el, recipe);
    if (done) hide(el);
    return done;
  };
}

/** Show a <dialog> with showModal(), then dissolve it in. Resolves true when landed, false when cancelled. */
export const openDialog = opener('dialog', showDialog);
/** Dissolve a <dialog> out, then close() it. Resolves true when closed, false when cancelled (it stays open). */
export const closeDialog = closer('dialog', hideDialog);
/** Unhide a toast, then dissolve it in. Resolves true when landed, false when cancelled. */
export const openToast = opener('toast', showHidden);
/** Dissolve a toast out, then hide it. Resolves true when hidden, false when cancelled. */
export const closeToast = closer('toast', hideHidden);
/** Unhide a tooltip, then dissolve it in. Resolves true when landed, false when cancelled. */
export const openTooltip = opener('tooltip', showHidden);
/** Dissolve a tooltip out, then hide it. Resolves true when hidden, false when cancelled. */
export const closeTooltip = closer('tooltip', hideHidden);

/* ── segmented control and disclosure ─────────────────────────────────────
   The same contract as the overlay helpers: the new state is set in the same
   task as the call, the dissolve plays, and what must wait for the out phase
   (unselecting the old segment, hiding the panel) happens in the same task as
   its resolution, and only when the out phase was not cancelled. */

const DOCUMENT_POSITION_PRECEDING = 2;

/** The attribute that carries a segment's state: aria-pressed on a toggle group, else aria-selected. */
function segmentAttr(item) {
  return typeof item.hasAttribute === 'function' && item.hasAttribute('aria-pressed') ? 'aria-pressed' : 'aria-selected';
}

/**
 * Select `item` in its segmented control. The item is selected at once and
 * dissolves in while the old selected item dissolves out, both on the
 * 'segmented' recipe, moving toward the new item (direction +1 when it follows
 * the old one in document order, -1 when it precedes it); the old item is
 * unselected when its out phase ends. The state attribute is aria-pressed when
 * the item carries it, aria-selected otherwise. Resolves true when both phases
 * land (or when the item was already the only selected one), false when
 * either is cancelled.
 */
export async function selectSegment(item) {
  if (!item || !item.style || typeof item.setAttribute !== 'function') {
    throw new TypeError('motion.js: selectSegment needs an element');
  }
  const attr = segmentAttr(item);
  const parent = item.parentElement || item.parentNode;
  const siblings = parent && parent.children ? Array.from(parent.children) : [];
  const olds = siblings.filter((s) => s !== item && s && typeof s.getAttribute === 'function' && s.getAttribute(attr) === 'true');
  if (!olds.length) {
    if (item.getAttribute(attr) === 'true') return true;
    item.setAttribute(attr, 'true');
    return dissolveIn(item, 'segmented');
  }

  const first = olds[0];
  const after = typeof item.compareDocumentPosition === 'function'
    && (item.compareDocumentPosition(first) & DOCUMENT_POSITION_PRECEDING) !== 0;
  const direction = after ? 1 : -1;

  item.setAttribute(attr, 'true');
  const phases = [
    dissolveIn(item, 'segmented', { direction }),
    ...olds.map((old) =>
      dissolveOut(old, 'segmented', { direction }).then((done) => {
        if (done) old.setAttribute(attr, 'false');
        return done;
      }),
    ),
  ];
  return (await Promise.all(phases)).every(Boolean);
}

/** The panel a disclosure button controls, through its aria-controls id. */
function disclosurePanel(button, name) {
  if (!button || typeof button.getAttribute !== 'function') {
    throw new TypeError(`motion.js: ${name} needs a button`);
  }
  const id = String(button.getAttribute('aria-controls') || '').trim().split(/\s+/)[0];
  if (!id) throw new TypeError(`motion.js: ${name} needs a button with aria-controls`);
  const doc = button.ownerDocument || globalThis.document;
  const panel = doc && typeof doc.getElementById === 'function' ? doc.getElementById(id) : null;
  if (!panel || !panel.style) throw new TypeError(`motion.js: ${name} found no element with id "${id}"`);
  return panel;
}

/**
 * Open a disclosure: set aria-expanded="true" on `button`, unhide its
 * aria-controls panel, then dissolve the panel in on the 'disclosure' recipe.
 * Resolves true when it lands, false when cancelled.
 */
export async function openDisclosure(button) {
  const panel = disclosurePanel(button, 'openDisclosure');
  button.setAttribute('aria-expanded', 'true');
  panel.hidden = false;
  return dissolveIn(panel, 'disclosure');
}

/**
 * Close a disclosure: set aria-expanded="false" on `button`, dissolve its
 * aria-controls panel out on the 'disclosure' recipe, then hide the panel in
 * the same task as the resolution. Resolves true when hidden, false when
 * cancelled (the panel stays shown).
 */
export async function closeDisclosure(button) {
  const panel = disclosurePanel(button, 'closeDisclosure');
  button.setAttribute('aria-expanded', 'false');
  const done = await dissolveOut(panel, 'disclosure');
  if (done) panel.hidden = true;
  return done;
}

/** Close the disclosure when aria-expanded is "true", open it otherwise. */
export async function toggleDisclosure(button) {
  disclosurePanel(button, 'toggleDisclosure');
  return button.getAttribute('aria-expanded') === 'true' ? closeDisclosure(button) : openDisclosure(button);
}

/* ── content swap ─────────────────────────────────────────────────────────
   Change what an element shows where it stands: a counter's number, a copy
   icon turning into a check. The element dissolves out on SWAP, `update`
   changes it in the same task as the out phase ends, and the same element
   dissolves back in; nothing is cloned or moved. */

/**
 * Dissolve `el` out, call update(el), then dissolve it in. Resolves true when
 * the in phase has landed, false when a later dissolve or swap on the same
 * element cancelled it (a later swap carries on from the mask level on
 * screen). Under reduced motion or a zero --sl-motion-fast, update runs at
 * once. If update throws, `el` dissolves back in and the promise rejects
 * with that error.
 */
export async function swapContent(el, update) {
  if (!el || !el.style) throw new TypeError('motion.js: an element is required');
  if (typeof update !== 'function') throw new TypeError('motion.js: swapContent needs an update function');

  const view = el.ownerDocument?.defaultView || globalThis;
  const raf = view.requestAnimationFrame || globalThis.requestAnimationFrame;
  const prev = running.get(el);
  const level = prev ? prev.level : -1;
  if (reducedMotion(view) || el.isConnected === false || typeof raf !== 'function' || !(num(token(view, el, SWAP.out[0])) > 0)) {
    prev?.cancel();
    update(el);
    return true;
  }

  const from = level >= 0 ? level / LEVELS : undefined;
  if (!(await play(el, SWAP, 'out', {}, from))) return false;
  try {
    update(el);
  } catch (err) {
    await play(el, SWAP, 'in');
    throw err;
  }
  return play(el, SWAP, 'in');
}

/* ── the agent-is-working family ──────────────────────────────────────────
   Three quiet states for work an agent is doing: a thinking matrix while it
   is busy, blocks that replace a skeleton as they arrive, and an image that
   loads through a mosaic. All three are on the 2px CONTROL_CELL_PX and the
   Bayer matrix, colour only from the --slc-* roles (in components.css for
   the matrix; the image brings its own), timing only from the motion tokens. */

/** The thinking matrix: 8 columns by 3 rows of cells. No token carries it. */
const THINKING_COLS = 8;
const THINKING_ROWS = 3;

/** The mosaic pass's block, in CSS px. No token carries it. */
const MOSAIC_BLOCK_PX = 8;

/** Is cell (i, j) of the thinking matrix on at step n? A wave that is full at
 *  column n mod 8 and thins through the Bayer threshold behind it. */
function thinkingOn(i, j, n) {
  const back = (((n - i) % THINKING_COLS) + THINKING_COLS) % THINKING_COLS;
  return 1 - back / THINKING_COLS > bayerAt(i, j);
}

/**
 * Draw the thinking matrix in `el` while `el`, or its closest ancestor that
 * carries aria-busy, has aria-busy="true". It steps once per --sl-motion-mid;
 * under reduced motion, or a zero step, it shows one still frame. When busy
 * ends the cells are removed and `el` is hidden. Returns a function that stops
 * watching and removes the cells.
 */
export function mountThinking(el) {
  if (!el || !el.ownerDocument) throw new TypeError('motion.js: mountThinking needs an element');
  const doc = el.ownerDocument;
  const view = doc.defaultView || globalThis;
  const setI = view.setInterval || globalThis.setInterval;
  const clearI = view.clearInterval || globalThis.clearInterval;

  let matrix = null;
  let cells = [];
  let timer = null;
  let step = 0;
  let active = false;

  const source = () => (typeof el.closest === 'function' && el.closest('[aria-busy]')) || el;
  const busy = () => source().getAttribute?.('aria-busy') === 'true';

  const paint = () => {
    for (const c of cells) c.node.toggleAttribute('data-on', thinkingOn(c.i, c.j, step));
  };
  const stopTimer = () => {
    if (timer !== null) clearI.call(view, timer);
    timer = null;
  };
  const clear = () => {
    stopTimer();
    active = false;
    matrix?.remove();
    matrix = null;
    cells = [];
  };
  const start = () => {
    active = true;
    el.hidden = false;
    matrix = doc.createElement('span');
    matrix.className = 'sl-thinking__matrix';
    matrix.setAttribute('aria-hidden', 'true');
    for (let j = 0; j < THINKING_ROWS; j++) {
      for (let i = 0; i < THINKING_COLS; i++) {
        const node = doc.createElement('span');
        node.className = 'sl-thinking__cell';
        matrix.append(node);
        cells.push({ node, i, j });
      }
    }
    el.prepend(matrix);
    step = 0;
    paint();
    const ms = num(token(view, el, MID));
    if (reducedMotion(view) || !(ms > 0) || typeof setI !== 'function') return;
    timer = setI.call(view, () => {
      step = (step + 1) % THINKING_COLS;
      paint();
    }, ms);
  };
  const sync = () => {
    if (busy()) {
      if (!active) start();
    } else {
      if (active) clear();
      el.hidden = true;
    }
  };

  const MO = view.MutationObserver || globalThis.MutationObserver;
  let observer = null;
  if (typeof MO === 'function') {
    // Watch the whole document's aria-busy, so the indicator follows its
    // closest busy ancestor even when that ancestor is set later.
    observer = new MO(sync);
    observer.observe(doc.documentElement || el, { attributes: true, attributeFilter: ['aria-busy'], subtree: true });
  }
  sync();

  return () => {
    observer?.disconnect();
    clear();
  };
}

/* ── the level meter ──────────────────────────────────────────────────────
   A live input level (a microphone while the user dictates) as a grid of 2px
   cells, 10 columns by 4 rows, lit from the left in the accent (the colours
   live in components.css). The front column is dithered through the Bayer
   matrix: its cell (i, j) is lit when bayerAt(i, j) is under the fractional
   part of the level, so the count rises with the level and never jumps back.
   set() only toggles data-on on cells built once; it reads no layout and no
   style, so it can run on every audio frame. */

/** The level meter: 10 columns by 4 rows of cells (20 x 8px). No token carries it. */
const LEVEL_COLS = 10;
const LEVEL_ROWS = 4;

/**
 * Build the level meter's cells in `el` (an .sl-level) once and return
 * { set(level), destroy() }. set clamps the level to 0..1 and treats a
 * non-number as 0; at 0 no cell is lit. Under reduced motion set() changes
 * nothing and the meter shows one still frame, the dither ramp. destroy()
 * removes the cells.
 */
export function mountLevel(el) {
  if (!el || !el.ownerDocument) throw new TypeError('motion.js: mountLevel needs an element');
  const doc = el.ownerDocument;
  const view = doc.defaultView || globalThis;

  const cells = [];
  const frag = typeof doc.createDocumentFragment === 'function' ? doc.createDocumentFragment() : null;
  for (let j = 0; j < LEVEL_ROWS; j++) {
    for (let i = 0; i < LEVEL_COLS; i++) {
      const node = doc.createElement('span');
      node.className = 'sl-level__cell';
      cells.push({ node, i, j });
      if (frag) frag.appendChild(node);
      else el.appendChild(node);
    }
  }
  if (frag) el.appendChild(frag);
  el.setAttribute('aria-hidden', 'true');

  const still = rampFrame({ cols: LEVEL_COLS, rows: LEVEL_ROWS });
  const showStill = () => {
    for (const c of cells) c.node.toggleAttribute('data-on', still[c.j * LEVEL_COLS + c.i] === 1);
  };

  const paint = (v) => {
    const x = Math.min(1, Math.max(0, v)) * LEVEL_COLS;
    const full = Math.floor(x);
    const frac = x - full;
    for (const c of cells) {
      const on = c.i < full || (c.i === full && bayerAt(c.i, c.j) < frac);
      c.node.toggleAttribute('data-on', on);
    }
  };

  if (reducedMotion(view)) showStill();
  else paint(0);

  return {
    set(level) {
      if (reducedMotion(view)) {
        showStill();
        return;
      }
      const v = typeof level === 'number' && !Number.isNaN(level) ? level : 0;
      paint(v);
    },
    destroy() {
      for (const c of cells) c.node.remove();
      cells.length = 0;
    },
  };
}

/**
 * Replace the skeleton in `container` with `blocks`: hide every .sl-skeleton
 * in it, then dissolve each block in on the skeleton recipe with its index,
 * so --sl-motion-stagger orders them. Each block is unhidden in the same task
 * as its dissolveIn call. Resolves when every block has landed: true, or
 * false when a later dissolve on one of them cancelled it.
 */
export async function revealBlocks(container, blocks) {
  if (!container) throw new TypeError('motion.js: revealBlocks needs a container');
  const skeletons = typeof container.querySelectorAll === 'function' ? container.querySelectorAll('.sl-skeleton') : [];
  for (const s of skeletons) s.hidden = true;
  const list = Array.from(blocks || []);
  const landed = await Promise.all(
    list.map((block, index) => {
      block.hidden = false;
      return dissolveIn(block, 'skeleton', { index });
    }),
  );
  return landed.every(Boolean);
}

/* The 64 positions of one 8x8 tile in the order the Bayer matrix fills them:
   ORDER[l] is the cell whose threshold is (l + 0.5) / 64, so level k shows
   ORDER[0..k-1], as levelCells(k) does. */
const ORDER = (() => {
  const out = [];
  for (let j = 0; j < TILE_CELLS; j++) {
    for (let i = 0; i < TILE_CELLS; i++) out[Math.round(bayerAt(i, j) * LEVELS - 0.5)] = [i, j];
  }
  return out;
})();

const loading = new WeakMap();

function loadImage(view, src) {
  const Img = view.Image || globalThis.Image;
  if (typeof Img !== 'function') return Promise.reject(new TypeError('motion.js: no Image in this environment'));
  const img = new Img();
  img.decoding = 'async';
  return new Promise((resolve, reject) => {
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`motion.js: could not load ${src}`));
    img.src = src;
  });
}

/**
 * Load `src` into `canvas` in two passes on 2px cells at the device pixel
 * ratio, each dithered in through the Bayer order over --sl-motion-slow on
 * --sl-motion-ease: an 8px mosaic of the image over the empty canvas, then
 * the image itself over the mosaic. aria-busy is "true" on the canvas while it
 * runs and "false" once the image has landed. Under reduced motion the image
 * is drawn at once. Resolves true when it has landed, false when a later
 * loadMosaic on the same canvas replaced it.
 */
export async function loadMosaic(canvas, src) {
  if (!canvas || typeof canvas.getContext !== 'function') throw new TypeError('motion.js: loadMosaic needs a canvas');
  const doc = canvas.ownerDocument;
  const view = doc?.defaultView || globalThis;
  const ticket = {};
  loading.set(canvas, ticket);
  const current = () => loading.get(canvas) === ticket;
  canvas.setAttribute('aria-busy', 'true');
  const land = () => {
    if (current()) {
      loading.delete(canvas);
      canvas.setAttribute('aria-busy', 'false');
    }
  };

  let img;
  try {
    img = await loadImage(view, src);
  } catch (err) {
    land();
    throw err;
  }
  if (!current()) return false;

  const dpr = view.devicePixelRatio || 1;
  const w = canvas.clientWidth || img.naturalWidth || img.width;
  const h = canvas.clientHeight || Math.round((w * (img.naturalHeight || img.height)) / (img.naturalWidth || img.width || 1));
  const W = Math.max(1, Math.round(w * dpr));
  const H = Math.max(1, Math.round(h * dpr));
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    land();
    return true;
  }

  const raf = view.requestAnimationFrame || globalThis.requestAnimationFrame;
  if (reducedMotion(view) || typeof raf !== 'function' || !(num(token(view, canvas, SLOW)) > 0)) {
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(img, 0, 0, W, H);
    land();
    return true;
  }

  const layer = () => {
    const c = doc.createElement('canvas');
    c.width = W;
    c.height = H;
    return c;
  };
  // The mosaic: the image at one pixel per 8px block, drawn back up unsmoothed.
  const bw = Math.max(1, Math.ceil(w / MOSAIC_BLOCK_PX));
  const bh = Math.max(1, Math.ceil(h / MOSAIC_BLOCK_PX));
  const small = doc.createElement('canvas');
  small.width = bw;
  small.height = bh;
  small.getContext('2d').drawImage(img, 0, 0, bw, bh);
  const mosaic = layer();
  const mctx = mosaic.getContext('2d');
  mctx.imageSmoothingEnabled = false;
  mctx.drawImage(small, 0, 0, bw * MOSAIC_BLOCK_PX * dpr, bh * MOSAIC_BLOCK_PX * dpr);
  const full = layer();
  full.getContext('2d').drawImage(img, 0, 0, W, H);

  const cell = CONTROL_CELL_PX * dpr;
  const cols = Math.ceil(W / cell);
  const rows = Math.ceil(H / cell);

  /** Draw the cells of levels [from, to) from `source`, clipped to those cells. */
  const reveal = (source, from, to) => {
    if (to <= from) return;
    ctx.save();
    ctx.beginPath();
    for (let l = from; l < to; l++) {
      const [ti, tj] = ORDER[l];
      for (let cj = tj; cj < rows; cj += TILE_CELLS) {
        for (let ci = ti; ci < cols; ci += TILE_CELLS) ctx.rect(ci * cell, cj * cell, cell, cell);
      }
    }
    ctx.clip();
    ctx.drawImage(source, 0, 0);
    ctx.restore();
  };

  const pass = (source) =>
    new Promise((resolve) => {
      let start = null;
      let level = 0;
      const tick = (ts) => {
        if (!current()) return resolve(false);
        if (reducedMotion(view)) {
          reveal(source, level, LEVELS);
          return resolve(true);
        }
        const now = Number.isFinite(ts) ? ts : (view.performance || globalThis.performance).now();
        if (start === null) start = now;
        const dur = num(token(view, canvas, SLOW));
        const p = dur > 0 ? Math.min(1, (now - start) / dur) : 1;
        const k = p >= 1 ? LEVELS : Math.min(LEVELS, Math.max(level, Math.round(easing(token(view, canvas, EASE))(p) * LEVELS)));
        reveal(source, level, k);
        level = k;
        if (level >= LEVELS) return resolve(true);
        raf.call(view, tick);
      };
      raf.call(view, tick);
    });

  ctx.clearRect(0, 0, W, H);
  if (!(await pass(mosaic))) return false;
  if (!(await pass(full))) return false;
  land();
  return true;
}
