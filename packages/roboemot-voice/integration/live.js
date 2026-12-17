/** Hands-free talking in a web page. The service finds the turns and handles interruptions: this only sends the microphone
 *  and plays what comes back. See SPEC.md, section 3.
 *
 *  Copy it together with capture.js from voice_service/dashboard, and serve both from one folder.
 *
 *      const talk = new LiveTalk("/voice/live", { on: (event) => console.log(event) });
 *      button.onclick = () => talk.start();   // must come from a click, or the browser refuses sound
 */

export class LiveTalk {
  #sources = new Set();
  #end = 0; // when the sound received so far has played, on the clock of the sound context

  /** `on` gets every event of the service, and {type: "closed"} when the conversation is over for any reason.
   *  `interrupt` false ignores the microphone during replies, for devices that cannot remove their own sound from it. */
  constructor(url, { language = null, interrupt = true, on = () => {} } = {}) {
    Object.assign(this, { url: new URL(url, location.href), language, interrupt, on });
    this.url.protocol = this.url.protocol.replace("http", "ws");
  }

  /** Throws when the microphone is blocked or missing. */
  async start() {
    this.context = new AudioContext();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia(
        { audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      await this.context.audioWorklet.addModule(new URL("capture.js", import.meta.url));
      await this.context.resume();
    } catch (error) {
      this.stop();
      throw error;
    }
    const rate = this.context.sampleRate; // the same both ways, so that nothing is converted here
    const socket = this.socket = new WebSocket(this.url);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => socket.send(JSON.stringify(
      { type: "hello", rate, play_rate: rate, language: this.language, interrupt: this.interrupt }));
    socket.onclose = () => this.stop();
    socket.onmessage = ({ data }) => {
      if (typeof data !== "string") return this.#play(new Int16Array(data));
      const event = JSON.parse(data);
      if (event.type === "ready") this.#listen();
      if (event.type === "cut") this.#silence();
      this.on(event);
    };
  }

  #listen() {
    const node = new AudioWorkletNode(this.context, "capture", { numberOfOutputs: 0 });
    node.port.onmessage = ({ data }) => {
      if (this.socket?.readyState === WebSocket.OPEN) {
        this.socket.send(Int16Array.from(data, (v) => Math.max(-1, Math.min(1, v)) * 32767));
      }
    };
    this.context.createMediaStreamSource(this.stream).connect(node);
  }

  #play(samples) {
    const { context } = this;
    const buffer = context.createBuffer(1, samples.length, context.sampleRate);
    buffer.copyToChannel(Float32Array.from(samples, (v) => v / 32768), 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    if (this.#end < context.currentTime) this.#end = context.currentTime + 0.05; // a little reserve, after a silence
    source.start(this.#end);
    this.#end += buffer.duration;
    this.#sources.add(source);
    source.onended = () => this.#sources.delete(source);
  }

  #silence() {
    for (const source of this.#sources) source.stop();
    this.#sources.clear();
    this.#end = 0;
  }

  /** Stops the reply, but not the conversation. */
  hush() {
    this.socket?.send(JSON.stringify({ type: "stop" }));
  }

  /** Ends the conversation. */
  stop() {
    if (!this.context) return;
    this.#silence();
    this.stream?.getTracks().forEach((track) => track.stop());
    this.context.close();
    if (this.socket) this.socket.onclose = null;
    this.socket?.close();
    this.context = this.stream = this.socket = null;
    this.on({ type: "closed" });
  }
}
