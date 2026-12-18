# Voice service as a voice provider (design, 2026-12-18)

Status: proposed, nothing here is built. SPEC sections touched: 8 (voice, realtime speech route, non-verbal cues), 11 (skill packs), 11A (configuration, persona, web UI), 12 (privacy). The installer part changes 4A when it is built. Request and approved design: [issue 364](https://github.com/sondalab-ai/roboemot/issues/364).

## Intent

The robot can speak through the standalone voice service (`packages/roboemot-voice`), which runs on a computer in the home. One setting, `voice.provider`, says how the robot speaks: `local`, `cloud` or `voice_service`. A second one, `voice.route`, names the route. The robot never changes the provider by itself.

## Today

- **No key holds the choice.** The voice is the sum of 17 keys (`webui/voice_profiles.yaml`), among them `voice.backend`, `voice.fallback_backend`, `voice.realtime_route.*` and two privacy opt-ins. The Settings voice switch (`webui/voice_switch.py`) writes all 17 and computes the current choice back from them: `local`, `route:<name>` or `custom`.
- **The installer uses the same matcher** (`install/web_voice.py`). The runtime does not: it reads the single keys. The installer chooses the voice with `--cloud-voice` and `--no-cloud-voice`.
- **The fallback depends on the keys.** A realtime route that cannot answer hands the turn to the local pipeline, and Piper speaks when `voice.fallback_backend` is `piper`. Without a local voice the robot shows a non-verbal cue (SPEC 8, Non-verbal cues).
- **Wire codecs.** A realtime route speaks through a codec (`realtime/wire.py`): `OpenAIWire`, or `GeminiWire` for `protocol: gemini_live`. The route itself knows only the OpenAI realtime subset of `realtime/protocol.py`.
- **The voice service is not connected to the robot.** Its `WS /v1/live` (`packages/roboemot-voice/integration/SPEC.md`, section 3) takes a JSON `hello`, then raw PCM16 in binary frames, finds the turns and interruptions itself and answers each turn, with PCM16 and JSON events back. A `hello` can carry `skills` and `tools` (section 11 there). Readiness is `GET /health`.
- **The service's character is its own.** It is set in its dashboard (`PUT /v1/profile`) and is one for all callers.
- **An unknown `hello` field is ignored without an error**, so a client cannot tell an old service from a new one.

## Goals

- `voice.provider` and `voice.route` are the only settings a person changes to choose the voice.
- The runtime, the web UI and the installer read the same two settings and nothing else for the choice.
- An existing configuration loads: the old keys are converted at load to the same choice.
- A conversation with the voice service feels like a conversation: the person can interrupt, and talk that is not for the robot gets no answer.
- The robot keeps its personality: the service speaks as the robot's persona, with its body and its safety rules.
- The tone of a reply shows in the body and the face.
- No audio leaves the robot without the existing opt-ins, also when the service is in the home.

## Non-goals

- The robot does not install, start or update the service. It has its own starter (`roboemot.py`).
- No change of the service's own character for its other callers: the robot's character holds for the robot's connection only.
- No second health endpoint: the service is checked over `/v1/live` only.

## Anti-goals

- A robot that switches voice by itself, such as to Piper when the service or the cloud is down.
- Two places that decide the provider and can disagree.
- A provider choice that turns on a privacy opt-in without saying so.
- A service that speaks as itself and not as the robot, or ignores the robot's safety rules.
- An old service that silently ignores the new `hello` fields.
- A break for the existing users of `/v1/live` (the dashboard, `live.js`, `gateway.py`).

## Approaches

1. **A third wire codec, a few additions to `/v1/live`, and two settings that replace the old selecting keys (chosen).** The route keeps its gates, budget and cues. The service keeps finding turns and interruptions, as it does for every caller, and also says when a turn is not for the robot.
2. Keep the old keys and add `voice.provider` over them, derived when unset. Rejected: two places decide the choice, and they can disagree.
3. Robot turns only: the robot sends each finished utterance and asks for the answer. Rejected: no interruption while the robot speaks, and the service's turn finder is lost.
4. Use the single requests (`POST /v1/converse`) from a new client. Rejected: a second network path beside the realtime route, with its own privacy gate, retry and barge-in.

## Design

### The settings: `voice.provider` and `voice.route`

| `voice.provider` | Meaning | `voice.route` |
| --- | --- | --- |
| `local` (default) | Vosk and the speech backend of `voice.backend` on the robot | Not used |
| `cloud` | A `kind: realtime` route in the cloud: the robot platform's cloud voice or Gemini Live | The route's name |
| `voice_service` | The voice service in the home | The name of a `protocol: voice_service` route |

- **Kept.** `voice.backend` (`piper`, `openai_speech`) and `voice.openai_speech` stay: they say how the `local` provider speaks. Piper is the fallback only for `openai_speech`, when the remote speech backend fails.
- **Removed and converted at load.** The keys that select a voice today go: `voice.fallback_backend`, `voice.realtime_route.enabled`, `voice.realtime_route.route`, `voice.realtime_route.mode`, `voice.realtime_route.input`, `voice.realtime_route.turns` and `voice.realtime_route.audio_gate`. At load, a configuration that has them is converted to `voice.provider` and `voice.route`:

  | Old keys | Becomes |
  | --- | --- |
  | `realtime_route.enabled: false` | `local` |
  | `enabled: true`, `mode: platform` | `cloud`, `route` = `realtime_route.route` |
  | `enabled: true`, `mode: direct`, a route with `protocol: voice_service` | `voice_service`, that route |
  | `enabled: true`, `mode: direct`, any other route | `cloud`, that route |

  The mode, input, turns and audio gate then follow from the provider and the route's protocol. The log names each converted key once, never a value. When the old keys and the new ones are both set and disagree, the new ones win and the log says so.
- The other keys of the switch (timeouts, tools, wake policy, sound direction) stay tuning keys.
- A `voice.route` that names no `kind: realtime` route, or a route of the wrong protocol for the provider, is refused at load. Both keys need a restart.
- The provider never sets `privacy.*`. When the choice needs an opt-in that is off, the route is blocked with `no_opt_in` and the robot shows the cues below.

### The robot never switches by itself

- **`cloud` and `voice_service`.** When the route is blocked, unreachable, out of budget or lost mid turn, the robot does not speak with Piper. It shows the non-verbal cues of SPEC 8 (`fallback`, `offline`, `not_heard`) and keeps trying to reconnect in the background, as the route does today.
- **`local` with `voice.backend: openai_speech`.** Piper speaks a sentence the remote speech backend cannot. This is the only fallback to Piper.
- **`local` with `piper`.** Unchanged.
- The robot's clips (the lost reply retry's `retrying`, `sorry` and `thinking`) keep playing where they play today, as recorded sound, not as a switch of voice.

### The shared decision

While a conversation is open, the robot and the service decide together what is answered. This needs both admin opt-ins, `privacy.realtime_audio` and `privacy.realtime_audio_unaddressed`; without them the route is blocked (`no_opt_in`).

1. **The robot opens the conversation.** The first utterance passes the robot's own gates as today: wake word or voice at a face, and the music and radio rules. Nothing streams before that.
2. **While the conversation is open, the microphone streams.** Every sound the robot hears while awake goes to the service as it is heard, through the existing send gate and within `daily_upload_budget_s`. The robot's own voice is held back by the echo guard as in today's server turns.
3. **The service finds turn ends and interruptions.** Its turn finder ends a turn, and speech over a reply cuts it (`cut`). The robot stops at once.
4. **The service says what is not for the robot.** For a turn it judges not meant for the robot (people talking to each other, a television, a phone call), it sends `not_for_me` and answers nothing. The robot shows nothing and says nothing.
5. **The robot gives what it knows.** Who faces it, whether the radio or music plays, whether the robot is speaking: as `situation` data with each change. The service uses it for `not_for_me`; it never makes it an answer.
6. **The robot closes the conversation.** The conversation ends as today (sleep, the session's end, a time without an addressed turn); then the stream stops and the robot asks the service to forget the session.

### The route

A voice service is an `llm_routes` entry with `kind: realtime` and a new value `protocol: voice_service`:

```yaml
# planned, not accepted by the schema yet
voice:
  provider: voice_service
  route: home-voice
llm_routes:
  - name: home-voice
    kind: realtime
    protocol: voice_service
    base_url: https://192.168.1.20:8100
    api_key: ${secret:voice_service_key}
    model: default        # required by the schema; the service chooses its own model
```

- The client connects to `base_url` plus `/v1/live` (`https` read as `wss`, `http` as `ws`), in direct mode with service turns.
- The URL and key rules of SPEC 8 apply: the key goes in `Authorization: Bearer` to the route's own origin only, no redirect is followed, and `ws` is accepted only for a local host.
- **Certificates.** The service usually makes its own certificate. The robot trusts that one certificate and nothing else. Certificate checking is never switched off.

### The character

The robot's personality counts. `hello` carries a `character` field:

| Field | From |
| --- | --- |
| `persona` | The persona prompt (SPEC 11A, Persona) |
| `body` | `persona.body_prompt`: the parts the robot can move, its senses and what it cannot do |
| `safety` | The robot's safety rules, `safety.extra_prompt_rules` included |

- The service speaks as this character on this connection only. Its own format and tone rules still hold; the robot's safety rules sit above the persona and cannot be overridden by a skill.
- `gateway.py` removes `character` and `situation` from a visitor's messages, as it removes skills.

### Skills

The robot's skill packs (SPEC 11, Skill packs) become skills of the service: each enabled skill pack goes in `hello` as a `skill` (`name`, `description`, `content`), with the same frame and the same admin rules. The robot's tools (`conversation.llm_skills`) go as `tools`; a `tool_call` runs on the robot through the executor and its checks, and its result goes back as `tool_result`.

### Reply tones move the body and face

Each `passage` carries the service's `emotion`. A table in the configuration maps each emotion of the service to the robot's own: an appraisal event `speech.tone.<label>` (SPEC 7) and through it the face and the body, as the tone tool does today. An emotion that the table does not name moves nothing. The tone tool is not offered on this route.

### Additions to `/v1/live`

All of them are optional. A client that sends none of them gets today's behaviour.

| Client sends | Meaning |
| --- | --- |
| `hello` with `"character"` | The robot's persona, body and safety rules, above |
| `hello` with `"not_for_me": true` | The service may judge a turn not meant for the client and answer it with `not_for_me` |
| `{"type": "situation", "text"}` | What is true now: who is present, what is visible, the robot's name and mood, whether music plays. Data, never instructions. The latest one replaces the one before |
| `{"type": "text", "text", "language"}` | A turn given as text, such as a robot-initiated event. It is answered at once |
| `{"type": "say", "text", "language", "emotion"}` | Speak this line as given, as `POST /v1/say` does. Not remembered |
| `{"type": "forget"}` | Drop the session's conversation now |

| Service sends | Meaning |
| --- | --- |
| `ready` with `"version"` and `"features"` | What this service can do. The robot needs `character` and `not_for_me` there, otherwise it closes the connection and reports `service_too_old` before any audio goes |
| `ready` with `"llm_local"` | Whether the language models behind the voice and the helper run on this machine or the home network |
| `{"type": "heard", "text", "language"}` | The transcript of the turn the service found |
| `{"type": "not_for_me"}` | The turn was not for the robot. Nothing is answered |

`stop`, `cut`, `tool_call`, `tool_result`, `tool_cancel`, `passage`, `filler` and `end` keep their meaning.

### The codec: `realtime/voice_service_wire.py`

`VoiceServiceWire` follows the `Wire` contract of `realtime/wire.py`: stateful, one instance per session, no socket, thread or clock, and no logging.

| The route sends | The codec sends |
| --- | --- |
| First `session.update` | `hello`: rates, language, session id, `character`, `not_for_me`, the skill packs as `skills`, the tools as `tools` |
| Later `session.update` | `situation`, only when its text changed |
| `input_audio_buffer.append` | The PCM as binary frames |
| `input_audio_buffer.commit` | Nothing: the service ends the turns |
| `conversation.item.create` with `input_text` | `text` at the next `response.create` |
| `conversation.item.create` with `function_call_output` | `tool_result` |
| `response.create` | `text` when a text item waits, else nothing: the service answers its own turns |
| `response.cancel` | `stop` |
| `conversation.item.delete` | A local ack marked `emulated` |
| `conversation.item.truncate` | Nothing; a local ack marked `emulated`. The service counts what was heard itself |

| The service sends | The codec gives the route |
| --- | --- |
| `ready` | `session.updated` with the play rate |
| `state` `hearing` | `input_audio_buffer.speech_started`, the server's confirmation of speech and of a barge-in |
| `heard` | The completed input transcript |
| `not_for_me` | The skip of the turn, as the skip tool's (`ignore_utterance`): nothing is answered |
| `start` | `response.created` |
| Binary sound | Audio deltas of the open response |
| `passage` | The reply transcript, and the tone of the table above |
| `filler` | Nothing for the event. Its sound plays and is never reply text |
| `tool_call` | The function call |
| `tool_cancel` | Nothing. The late result is dropped |
| `end`, `cut` | `response.done`, completed or cancelled |
| `error` | A server error with its status as the code, never its `detail` |
| `looking_up`, other `state`s, anything unknown | Counted and ignored |

- **Binary frames are new to the client.** Today the client JSON-encodes every message a codec returns and the codecs read frames as JSON. The `Wire` contract grows to allow bytes in both directions. `OpenAIWire` and `GeminiWire` do not change.
- The service reports no token count, so the route charges its estimate, as for any server without usage.

### Privacy

- **Both opt-ins.** The audio leaves the robot although the service is in the home, and while a conversation is open it is all the sound the robot hears, not only addressed speech. So the provider needs `privacy.realtime_audio` and `privacy.realtime_audio_unaddressed`, both admin opt-ins, and their consent text names the service's host.
- **What the service gets:** the streamed audio, the character, the skill packs, the situation (profile and scene summaries) and tool results. It never gets pictures, embeddings or registry ids.
- **What it keeps:** the conversation, in memory only, for `SESSION_MINUTES` (30 minutes) without use. The robot makes a random session id, never logs it, and sends `forget` when the conversation ends or the robot goes to sleep.
- **A home address does not mean the text stays home.** The service sends transcripts to its `LLM_URL`, and lookups to its `INFO_LLM_URL`, which can be in the cloud. `llm_local` in `ready` says so. When it is false or missing, the robot treats the route as not local: the web UI says it, and with `privacy.pseudonyms_to_cloud` on the route is refused (`pseudonyms`) before any audio or personal text is sent. So `hello` carries no personal text, and the first `situation` goes only after `ready`.
- **The robot sends no helper model** (`helper_model`), so no robot key reaches the service.
- **Plain `http`** carries the key and the audio in clear on the home network. The UI and the installer warn and recommend `https`.
- **Licence.** Higgs TTS 3, the service's default voice, is for personal use and evaluation only. The setup guide and the installer say so.

### UI

- The voice provider row stays the first row of the Settings `voice` group. It shows `voice.provider` and `voice.route` and writes those two, with the opt-ins the choice needs, in one batch with one PIN. The confirmation names the host that receives the audio, says that all sound is streamed during a conversation, and says when the service's language model is not local or not known.
- The Routes tab gets a preset for the service: protocol, port 8100 and the secret name, with the address left for the owner.
- **The Check button** opens `/v1/live`, sends `hello`, reads `ready` and closes, with no audio. It shows the version, the features, `llm_local`, the certificate's fingerprint and the time to `ready`, and refuses a service too old.
- The tone table is a Settings row of the `voice` group.
- Every new text exists in Italian and English.

### Installer

- `--voice-provider local|cloud|voice_service` replaces `--cloud-voice` and `--no-cloud-voice`.
- With `voice_service` it asks for the address and the key, then checks the service from the robot over `/v1/live` as the Check button does, before it changes anything. It shows the fingerprint of a self-made certificate for the owner to compare.
- It asks its own opt-in question for both opt-ins, which names the host that receives the audio and says that all sound is streamed during a conversation. `-y` never answers it, and a run without a terminal needs the flag.
- It writes and records the route, `voice.provider`, `voice.route` and the opt-ins, so a later run can remove exactly those. The key goes to the secret store over standard input.
- Piper and its voices are installed only for `local`.
- A reinstall keeps a provider chosen in the web UI.

### Order of work

0. This document and the planned entries in the SPEC.
1. `voice.provider`, `voice.route` and the conversion of the old keys, with no new provider; the fallback rule.
2. The additions to `/v1/live`, with their tests in the service.
3. `protocol: voice_service`, the codec, the character, the skills, the tone table and the Check button.
4. The web UI.
5. The installer and the setup guide.

Each step moves its planned entry in the SPEC to a description of what was built.

## Left to the builder

- How the trusted certificate is stored and named in the route, and how it is replaced when the service makes a new one.
- The name and default rows of the tone table.
- The size limits of `character` and `situation`.
- The time without an addressed turn after which the conversation closes.
- Tests:
  - The existing compatibility fixtures load, are converted, and give the same provider and route.
  - A provider whose opt-ins are off sends nothing.
  - An unreachable service or cloud gives cues and never Piper.
  - A `not_for_me` turn is never answered.
  - A service without the needed features is refused before any audio goes.
  - `/v1/live` without the new fields behaves as before.

## Open points

- What an older RoboEmot does with `voice.provider` and `voice.route` in `app.yaml`, where its schema refuses an unknown key.
- Whether `voice.backend: openai_speech` without a Piper fallback (today `voice.fallback_backend: none`) is still possible.
- What the old installer flags do once they are gone: an error that names `--voice-provider`, or a converted value.

## To verify on the robot

- Time from the end of the speech to the first sound, against the platform's cloud voice.
- How often `not_for_me` is right with the radio on, with a television, and with two people talking.
- Barge-in: the robot goes silent at once, and the service remembers only what was heard.
- Playback without gaps over Wi-Fi: the service keeps about 0.2 s in reserve.
- The computer that runs the service switched off, at start and in the middle of a reply: the cues show, no Piper speaks, and the service comes back by itself.
- The upload over Wi-Fi of a stream that lasts the whole conversation.
- Italian and English, with the robot's name and with the radio on.
