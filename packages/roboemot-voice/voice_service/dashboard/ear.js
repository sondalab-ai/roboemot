/** Listens all the time and says when someone starts and stops talking. Nothing leaves the browser from here. */

const PIECE = 0.02;      // seconds
const BEFORE = 1;        // seconds kept from before the voice was noticed, so the first word is whole
const SILENCE = 1;       // seconds of silence that end a turn
const AFTER_LITTLE = 1.3; // the same after a word or two: more is probably coming
const AFTER_A_WORD = 0.6; // the same for a word or two while a reply plays: it waits to know whether to go on
const VOICELESS = 2;     // seconds without a voice that end a turn, however loud the room is
const LITTLE = 0.6;      // seconds of voice that count as a word or two
const NOISE = 0.24;      // seconds of voice below which it was a cough or a click
const SURE = 0.7;        // seconds of voice after which it is certainly meant

/** Finds turns in a stream of 20 ms pieces. Separate from the microphone, so that it can be tried with recordings. */
export class TurnFinder {
  #floor = 0.004; // the loudness of the room
  #recent = [];   // whether each of the last pieces had a voice
  #last = new Float32Array(0);
  #kept = [];
  #quiet = 0;
  #voiceless = 0;
  #sure = false;
  #guarded = false;
  talking = false;
  voiced = 0;     // seconds

  constructor(rate, longest) {
    this.step = Math.max(1, Math.round(rate / 8000));
    this.rate = rate / this.step;
    this.longest = longest;
  }

  /** `guarded` while the reply plays: its echo must not count, so a voice has to be louder and last longer.
   *  Returns "start", "sure", "end", "noise" or null. After "end", take() has the sound. */
  feed(piece, guarded = false) {
    this.#kept.push(piece);
    const loud = Math.sqrt(piece.reduce((sum, v) => sum + v * v, 0) / piece.length);
    const hum = this.#hum(piece);
    // Noticing a voice takes more than following it to its soft end.
    const voice = this.talking ? loud > Math.max(0.004, this.#floor * 1.6) && hum > 0.45
      : loud > Math.max(guarded ? 0.02 : 0.008, this.#floor * (guarded ? 4 : 3)) && hum > 0.55;
    this.#recent.push(voice);
    if (this.#recent.length > 25) this.#recent.shift();

    if (!this.talking) {
      this.#floor = Math.min(0.05, loud < this.#floor ? this.#floor * 0.8 + loud * 0.2 : this.#floor * 0.99 + loud * 0.01);
      const enough = 6; // pieces, so 0.12 s, of the last 0.36 or 0.3 s
      if (this.#recent.slice(guarded ? -18 : -15).filter(Boolean).length >= enough) {
        this.talking = true;
        this.voiced = enough * PIECE;
        this.#quiet = this.#voiceless = 0;
        this.#sure = false;
        this.#guarded = guarded;
        return "start";
      }
      const keep = Math.round((BEFORE + 0.5) / PIECE);
      if (this.#kept.length > keep) this.#kept.shift();
      return null;
    }

    if (voice) {
      this.voiced += PIECE;
      this.#quiet = this.#voiceless = 0;
    } else {
      this.#voiceless += PIECE;
      if (loud < Math.max(0.006, this.#floor * 2)) this.#quiet += PIECE; // an "s" or a breath is no silence
    }
    if (!this.#sure && this.voiced >= SURE) {
      this.#sure = true;
      return "sure";
    }
    const enough = this.voiced >= LITTLE ? SILENCE : this.#guarded ? AFTER_A_WORD : AFTER_LITTLE;
    if (this.#quiet < enough && this.#voiceless < VOICELESS
      && this.#kept.length * PIECE < this.longest) return null;
    this.talking = false;
    this.#recent = [];
    if (this.voiced >= NOISE) return "end";
    this.take();
    return "noise";
  }

  /** Everything kept so far, as one array. */
  take() {
    const all = join(this.#kept);
    this.#kept = [];
    return all;
  }

  /** How regular the sound is, from 0 to 1. Voices repeat 70 to 400 times a second; keys, clicks and fans do not. */
  #hum(piece) {
    const small = new Float32Array(Math.floor(piece.length / this.step));
    for (let i = 0; i < small.length; i++) {
      for (let k = 0; k < this.step; k++) small[i] += piece[i * this.step + k] / this.step;
    }
    const x = join([this.#last, small]);
    this.#last = small;
    let best = 0;
    for (let lag = Math.floor(this.rate / 400); lag <= Math.min(this.rate / 70, x.length * 0.6); lag++) {
      let both = 0, a = 1e-9, b = 1e-9;
      for (let i = lag; i < x.length; i++) {
        both += x[i] * x[i - lag];
        a += x[i] * x[i];
        b += x[i - lag] * x[i - lag];
      }
      best = Math.max(best, both / Math.sqrt(a * b));
    }
    return best;
  }
}

export function join(parts) {
  const all = new Float32Array(parts.reduce((sum, p) => sum + p.length, 0));
  let at = 0;
  for (const part of parts) {
    all.set(part, at);
    at += part.length;
  }
  return all;
}

export function toWav(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, letters) => [...letters].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((v, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 32767, true));
  return new Blob([view], { type: "audio/wav" });
}

/** The microphone with a TurnFinder behind it. `on` gets "start", "sure", "noise" and "end" with the sound. */
export class Ear {
  talking = false;

  /** `guarded` says whether a reply is playing, `deaf` whether to ignore everything now. */
  static async open(stream, { longest, guarded, deaf, on, level }) {
    const ear = new Ear();
    ear.stream = stream;
    ear.context = new AudioContext();
    try {
      await ear.context.audioWorklet.addModule(new URL("capture.js", import.meta.url));
      await ear.context.resume();
    } catch (error) {
      ear.close();
      throw error;
    }
    ear.rate = ear.context.sampleRate;
    ear.node = new AudioWorkletNode(ear.context, "capture", { numberOfOutputs: 0 });
    let finder = new TurnFinder(ear.rate, longest);
    ear.node.port.onmessage = ({ data }) => {
      if (ear.closed) return;
      if (deaf()) {
        if (ear.talking) on("noise");
        ear.talking = false;
        finder = new TurnFinder(ear.rate, longest);
        return level(0);
      }
      level(Math.min(1, Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length) * 6));
      const event = finder.feed(data, guarded());
      ear.talking = finder.talking;
      if (event) on(event, event === "end" ? finder.take() : null);
    };
    ear.context.createMediaStreamSource(stream).connect(ear.node);
    return ear;
  }

  close() {
    this.closed = true;
    this.stream.getTracks().forEach((track) => track.stop());
    this.context.close();
  }
}
