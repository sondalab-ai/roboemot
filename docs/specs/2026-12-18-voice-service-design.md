# Voice service as a voice provider (design, 2026-12-18)

Status: proposed, nothing here is built. SPEC sections touched: 8 (voice, realtime speech route), 11A (configuration, web UI), 12 (privacy). The installer part changes 4A when it is built. Request: [issue 364](https://github.com/sondalab-ai/roboemot/issues/364).

## Intent

The robot can speak through the standalone voice service (`packages/roboemot-voice`), which runs on a computer in the home. One setting, `voice.provider`, says which provider the robot speaks through: the local pipeline, the platform's cloud voice, Gemini Live or the voice service.

## Today

- **No key holds the choice.** The voice is the sum of 17 keys (`webui/voice_profiles.yaml`), among them `voice.backend`, `voice.fallback_backend`, `voice.realtime_route.*` and two privacy opt-ins. The Settings voice switch (`webui/voice_switch.py`) writes all 17 and computes the current choice back from them: `local`, `route:<name>` or `custom`.
- **The installer uses the same matcher** (`install/web_voice.py`). The runtime does not: it reads the single keys.
- **Wire codecs.** A realtime route speaks through a codec (`realtime/wire.py`): `OpenAIWire`, or `GeminiWire` for `protocol: gemini_live`. The route itself knows only the OpenAI realtime subset of `realtime/protocol.py`.
- **The voice service is not connected to the robot.** Its `WS /v1/live` (`packages/roboemot-voice/integration/SPEC.md`, section 3) takes a JSON `hello`, then raw PCM16 in binary frames, and sends PCM16 and JSON events back.
- **`/v1/live` finds the turns itself and answers each one.** The robot works the other way round: its listener decides what is addressed, sends one finished utterance as a burst faster than real time, reads the transcript, and only then asks for an answer or deletes the turn. `/v1/live` has no way to end a turn, to hold an answer or to forget a turn.
- **It has no way to say a fixed line or take a typed turn on the live connection** (`POST /v1/say` and `/v1/reply` do it over HTTP).
- **An unknown `hello` field is ignored without an error**, so a client cannot tell an old service from a new one.

## Goals

- `voice.provider` is the one setting a person changes to choose the voice.
- The runtime, the web UI and the installer take the choice from one shared decision.
- An existing configuration loads unchanged and resolves to the same values and the same voice.
- The robot decides what is addressed and what is answered, as with every realtime route in robot turns.
- No audio leaves the robot without the existing opt-in, also when the service is in the home.
- The robot still answers when the computer that runs the service is off.

## Non-goals

- No removal or rename of `voice.backend`, `voice.fallback_backend` or `voice.realtime_route.*`.
- The robot does not install, start or update the service. It has its own starter (`roboemot.py`).
- No server turns and no streamed microphone with this provider: robot turns only.
- The robot does not change the service's character (`PUT /v1/profile`): it is one for all callers and is set in the service's dashboard.
- The reply's tone does not move the body in the first version. The codec counts it and drops it.

## Anti-goals

- Two places that decide the provider and can disagree.
- A provider choice that turns on a privacy opt-in without saying so.
- A service that answers a lyric, or speech the robot did not judge addressed.
- An old service that silently ignores the new `hello` fields and answers by itself.
- A break for the existing users of `/v1/live` (the dashboard, `live.js`, `gateway.py`).

## Approaches

1. **A third wire codec, small additions to `/v1/live`, and one provider setting over the existing keys (chosen).** The route keeps its gates, retries, fallback, budget and cues. Cost: the service needs a mode in which the client owns the turns.
2. Give the service an OpenAI realtime endpoint and use `OpenAIWire`. No new codec, but the service must imitate items, truncation and responses it does not have, and it loses passages, emotions and its helper.
3. Use the single requests (`POST /v1/converse`) from a new client. No change to the service, but a second network path beside the realtime route, with its own privacy gate, retry and barge-in. Rejected.

## Design

### The setting: `voice.provider`

| Value | Meaning |
| --- | --- |
| null (default) | Derived: the choice is computed from the existing keys, as today |
| `local` | Piper and Vosk on the robot |
| `route:<name>` | The `kind: realtime` route of that name: the platform's, Gemini Live or the voice service |

- The values are the ids the voice switch already uses. `custom` is a result, never a value that can be set.
- With null nothing changes: every existing key is read as today. No migration writes the key.
- With a value, the provider sets the keys that select a voice: `voice.realtime_route.{enabled, route, mode, input}`, `voice.backend` and `voice.fallback_backend`. When one of them is also set to something else, the provider wins, and the log and the debug report name the key once, never its value.
- The provider never sets `privacy.*`. When the choice needs an opt-in that is off, the route is blocked with `no_opt_in` and the local pipeline answers, as today.
- The other keys of the switch (timeouts, tools, wake policy, sound direction) stay tuning keys, read from the configuration.
- A `route:<name>` that names no `kind: realtime` route is refused at load, like `voice.realtime_route.route` today. The key needs a restart.

### The shared decision

One function in core, with no web UI or installer import, takes the effective configuration and the platform's voice profile. It returns the choice id, whether it was set or derived, the selecting keys with their values, and the overridden keys.

- **Order.** A set `voice.provider` wins. Otherwise the choice is matched from the existing keys with the rules of `voice_profiles.yaml`. No match is `custom`, and the single keys then apply as they are.
- **Users.** The runtime builds the listener, the speech output and the realtime route from it. The voice switch shows it. The installer reports it and keeps a choice made in the web UI.
- **Private keys.** The decision never returns the value of a privacy opt-in. The web UI compares those only after the PIN, as today.
- It decides the configured provider only. Whether the session is up, and the fallback for one turn, stay with the realtime route.

### The route

A voice service is an `llm_routes` entry with `kind: realtime` and a new value `protocol: voice_service`:

```yaml
# planned, not accepted by the schema yet
voice:
  provider: route:home-voice
llm_routes:
  - name: home-voice
    kind: realtime
    protocol: voice_service
    base_url: https://192.168.1.20:8100
    api_key: ${secret:voice_service_key}
    model: default        # required by the schema; the service chooses its own model
```

- The client connects to `base_url` plus `/v1/live` (`https` read as `wss`, `http` as `ws`), in `mode: direct` with `turns: robot`, both checked at load as for `gemini_live`.
- The URL and key rules of SPEC 8 apply: the key goes in `Authorization: Bearer` to the route's own origin only, no redirect is followed, and `ws` is accepted only for a local host.
- The service usually makes its own certificate. The robot trusts that one certificate and nothing else. Certificate checking is never switched off.
- Its profile in `voice_profiles.yaml` is that of a direct route, with two differences: `voice.backend` and `voice.fallback_backend` stay `piper`, because a computer in the home is often off, and `privacy.realtime_audio_unaddressed` is false, because with robot turns it can never act.

### Additions to `/v1/live`

All of them are optional. A client that sends none of them gets today's behaviour.

| Client sends | Meaning |
| --- | --- |
| `hello` with `"turns": "client"` | The client marks the turns. The service runs no turn finder and no interruption on this connection, and takes sound faster than real time |
| `hello` with `"instructions"` | Rules from the robot, such as `safety.extra_prompt_rules`. Below the service's own rules, like a skill |
| `{"type": "turn_start", "turn"}`, binary sound, `{"type": "turn_end", "turn"}` | One finished utterance |
| `{"type": "answer", "turn"}` | Answer this turn now |
| `{"type": "forget", "turn"}` | Drop this turn. Nothing of it is remembered |
| `{"type": "text", "turn", "text", "language"}` | A turn given as text. It is answered at once |
| `{"type": "say", "text", "language", "emotion"}` | Speak this line as given, as `POST /v1/say` does. Not remembered |
| `{"type": "situation", "text"}` | What is true now: who is present, what is visible, the robot's name and mood. Data, never instructions. The latest one replaces the one before |

| Service sends | Meaning |
| --- | --- |
| `ready` with `"version"` and `"features"` | What this service can do. The robot needs `client_turns` there, otherwise it closes the connection and reports `service_too_old` |
| `ready` with `"llm_local"` | Whether the language models behind the voice and the helper run on this machine or the home network |
| `{"type": "heard", "turn", "text", "language", "emotions", "delivery", "sounds"}` | The transcript of the turn. An empty `text` means no speech |

- **Who decides what.** The robot decides whether an utterance is addressed (wake word, voice at a face, music and radio rules) and whether a heard turn is answered. The service decides the words and the tone. With client turns it never answers before `answer`.
- A heard turn that gets neither `answer` nor `forget` is forgotten after a time limit and holds no place in the queue meanwhile.
- `stop`, `cut`, `tool_call`, `tool_result`, `tool_cancel`, `passage`, `filler` and `end` keep their meaning.
- `gateway.py` removes `instructions` and `situation` from a visitor's messages, as it removes skills.

### The codec: `realtime/voice_service_wire.py`

`VoiceServiceWire` follows the `Wire` contract of `realtime/wire.py`: stateful, one instance per session, no socket, thread or clock, and no logging.

| The route sends | The codec sends |
| --- | --- |
| First `session.update` | `hello`: rates, language, session id, `turns: client`, instructions, the offered skills as `tools` |
| Later `session.update` | `situation`, only when its text changed |
| `input_audio_buffer.append` | `turn_start` before the first piece, then the PCM as binary frames |
| `input_audio_buffer.commit` | `turn_end` |
| `conversation.item.create` with `input_text` | Nothing yet; kept for the next `response.create` |
| `conversation.item.create` with `function_call_output` | `tool_result` |
| `response.create` | `answer`, or `text` when a text item waits. After tool results nothing: the service goes on by itself |
| `response.cancel` | `stop` |
| `conversation.item.delete` | `forget` while the turn is not answered, otherwise a local ack marked `emulated` |
| `conversation.item.truncate` | Nothing; a local ack marked `emulated`. The service counts what was heard itself |

| The service sends | The codec gives the route |
| --- | --- |
| `ready` | `session.updated` with the play rate |
| `heard` | The completed input transcript, after speech boundaries counted from the sound sent |
| `start` | Nothing: `response.created` is answered locally at `response.create`, as in `GeminiWire` |
| Binary sound | Audio deltas of the open response |
| `passage` | The reply transcript |
| `filler` | Nothing for the event. Its sound plays and is never reply text |
| `tool_call` | The function call, then the end of that response. What follows the result belongs to the next one |
| `tool_cancel` | Nothing. The late result is dropped |
| `end`, `cut` | `response.done`, completed or cancelled |
| `error` | A server error with its status as the code, never its `detail` |
| `state`, `looking_up`, anything unknown | Counted and ignored |

- **Binary frames are new to the client.** Today the client JSON-encodes every message a codec returns and the codecs read frames as JSON. The `Wire` contract grows to allow bytes in both directions. `OpenAIWire` and `GeminiWire` do not change.
- The service reports no token count, so the route charges its estimate, as for any server without usage.
- `heard.emotions` can feed the events `speech.tone.<label>`, through a table to `voice.realtime_route.tone_labels`. The tone tool is then not offered.

### Privacy

- **The same opt-in.** `privacy.realtime_audio` is needed although the service is in the home, because the audio leaves the robot. Only addressed utterances go. `privacy.realtime_audio_unaddressed` is never needed.
- **What the service gets:** the audio of addressed utterances, the instructions, the situation (profile and scene summaries) and tool results. It never gets pictures, embeddings or registry ids.
- **What it keeps:** the conversation, in memory only, for `SESSION_MINUTES` (30 minutes) without use. The robot makes a random session id, never logs it, and asks the service to delete the session when the conversation ends or the robot goes to sleep.
- **A home address does not mean the text stays home.** The service sends transcripts to its `LLM_URL`, and lookups to its `INFO_LLM_URL`, which can be in the cloud. `llm_local` says so. When it is false or missing, the robot treats the route as not local: the web UI says it, and with `privacy.pseudonyms_to_cloud` on the route is refused (`pseudonyms`) before any audio or personal text is sent. So `hello` carries no personal text (its tools name no person in view), and the first `situation` goes only after `ready`.
- **The robot sends no helper model** (`helper_model`), so no robot key reaches the service.
- **Plain `http`** carries the key and the audio in clear on the home network. The UI and the installer warn and recommend `https`.
- **Licence.** Higgs TTS 3, the service's default voice, is for personal use and evaluation only. The setup guide and the installer say so.

### UI

- The voice provider row stays the first row of the Settings `voice` group. It shows the shared decision and, on save, writes `voice.provider` together with the keys it writes today, in the same batch with one PIN. An older version of RoboEmot then drops the saved `voice.provider` with a warning and still finds the same voice in the old keys.
- A voice service route is one more choice there. The confirmation names the host that receives the audio, as for every route, and says when its language model is not local or not known.
- The Routes tab gets a preset for it: protocol, port 8100 and the secret name, with the address left for the owner. The route check shows the service's version, its features and the time to the first sound.
- A keyed route needs the endpoint acknowledgement as today. A service on the robot's own loopback address can be set only in the configuration file (existing rule).
- Every new text exists in Italian and English.

### Installer

- A new flag, `--voice-provider local|cloud|service`. `--cloud-voice` and `--no-cloud-voice` stay and mean what they mean today.
- With `service` it asks for the address and the key, then asks the service's `GET /health` from the robot, before it changes anything. It shows the fingerprint of a self-made certificate for the owner to compare.
- It asks its own opt-in question, which names the host that receives the audio. `-y` never answers it, and a run without a terminal needs the flag.
- It writes and records the route, `voice.provider`, the keys of the profile and the opt-in, so a later run can remove exactly those. The key goes to the secret store over standard input.
- Piper and its voices stay installed, as the fallback.
- A plain reinstall writes no `voice.provider` on a robot that has none, and a provider chosen in the web UI is kept.

### Order of work

0. This document and the planned entries in the SPEC.
1. The shared decision and `voice.provider`, with no new provider.
2. The additions to `/v1/live`, with their tests in the service.
3. `protocol: voice_service`, the codec and the route check.
4. The web UI.
5. The installer and the setup guide.

Each step moves its planned entry in the SPEC to a description of what was built.

## Left to the builder

- The module and name of the shared decision.
- How the trusted certificate is stored and named in the route, and how it is replaced when the service makes a new one.
- How the route hands the codec the rules and the situation apart: today both are one `instructions` text.
- What an older RoboEmot does with `voice.provider` in `app.yaml`, where its schema refuses an unknown key (the installer writes it there).
- How a fixed line reaches the codec: today the route sends it as instructions to say a line, and the codec needs the line itself for `say`.
- The time limit for a heard turn without an answer, and the size limits of `instructions` and `situation`.
- The table from the service's emotions to the tone labels.
- Tests:
  - The existing compatibility fixtures load with `voice.provider` null and resolve to the same values.
  - The runtime, the web UI and the installer give the same choice for the same configuration.
  - A provider that needs an opt-in that is off sends nothing.
  - A forgotten turn is neither answered nor remembered.
  - A service without `client_turns` is refused before any audio goes.
  - `/v1/live` without the new fields behaves as before.

## To verify on the robot

- Time from the end of the speech to the first sound, against the platform's cloud voice. The service listens only once the turn is over, and its README gives about 5 s for a short reply.
- Whether the default `transcript_timeout_s` and `first_token_timeout_s` suit the service. Set the profile's values from the measured times.
- Barge-in: the robot goes silent at once, and the service remembers only what was heard.
- Playback without gaps over Wi-Fi: the service keeps about 0.2 s in reserve.
- The computer that runs the service switched off, at start and in the middle of a reply: the local voice answers, and the service comes back by itself.
- CPU of the robot during a conversation, with Piper kept as the fallback.
- Italian and English, with the robot's name and with the radio on.
