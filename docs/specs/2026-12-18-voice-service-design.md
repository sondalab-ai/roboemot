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

- **Kept.** `voice.backend` and `voice.openai_speech` stay: they say how the `local` provider speaks. `voice.backend` keeps two values, `piper` and `openai_speech`. The values `none` and `kokoro` are removed, and one found at load becomes `piper`. `openai_speech` always has Piper as its fallback, for when the remote speech backend fails.
- **Removed and converted at load.** The keys that select a voice today go: `voice.fallback_backend`, `voice.realtime_route.enabled`, `voice.realtime_route.route`, `voice.realtime_route.mode`, `voice.realtime_route.input`, `voice.realtime_route.turns` and `voice.realtime_route.audio_gate`. The conversion covers both places that can hold them, `app.yaml` and the saved web settings. It reads their merged values and gives `voice.provider` and `voice.route`:

  | Old keys | Becomes |
  | --- | --- |
  | `realtime_route.enabled: false` | `local` |
  | `enabled: true`, `mode: platform` | `cloud`, `route` = `realtime_route.route` |
  | `enabled: true`, `mode: direct`, a route | `cloud`, that route |

  The mode, input, turns and audio gate then follow from the provider and the route's protocol. The log names each converted key once, never a value. When the old keys and the new ones are both set and disagree, the new ones win and the log says so.
- **The robot always starts.** The old keys are listed under `dropped` in `config/moved_settings.yaml`, so after the conversion they are ignored wherever they are found and never make the load fail.
- The other keys of the switch (timeouts, tools, wake policy, sound direction) stay tuning keys.
- A `voice.route` that names no `kind: realtime` route, or a route of the wrong protocol for the provider (a `voice_service` route with `cloud`, any other route with `voice_service`), is refused when the web UI, the installer or any other save writes it: one key, a batch, or a change of the route's protocol; the batch is judged on its final state, so both keys can be changed in either order. An empty route is always accepted, and `local` accepts any route. Found at load (`app.yaml`, the saved web settings, an old file converted to `cloud` on a `voice_service` route), it does not stop the robot: the route is blocked with `no_route`, the log says so once, and the robot shows the cues below; a save of another setting keeps the pair. Both keys need a restart.
- The provider never sets `privacy.*`. When the choice needs an opt-in that is off, the route is blocked with `no_opt_in` and the robot shows the cues below.

### The robot never switches by itself

- **`cloud` and `voice_service`.** When the route is blocked, unreachable, out of budget or lost mid turn, the robot does not speak with Piper. It plays its saved lines where the lost reply retry does, else shows the non-verbal cues of SPEC 8 (`fallback`, `offline`, `not_heard`), and keeps trying to reconnect in the background, as the route does today.
- **`local` with `voice.backend: openai_speech`.** Piper speaks a sentence the remote speech backend cannot. This is the only fallback to Piper.
- **`local` with `piper`.** Unchanged.
- **The saved lines are not a switch of voice.** They are recorded sound in the provider's own voice. With `cloud` they work as today.

### The saved lines with the voice service

Owner decision: with `voice_service`, the `retrying` and `sorry` clips of the lost reply retry (SPEC 8) stay saved on the robot, so they play when the computer that runs the service is off. A clip that is missing gives the cue, as today.

- The robot records them with `say` while it is idle. The sound is captured and not played.
- `ready` names the service's active voice, which is part of the clip's key. After a voice change the robot records the clips again.
- The `thinking` clip is off with this provider: the service has its own thinking sounds (`filler`).
- **Built (step 9d).** The clip recorder records nothing through a `voice_service` route and no clip plays there, the `thinking` clip included; a reply the service cannot give shows the cue. Recording the `retrying` and `sorry` clips with `say` is a later step.

### The shared decision

While a conversation is open, the robot and the service decide together what is answered: the robot checks each speech segment before it leaves, and the service judges each turn it gets. This needs both admin opt-ins, `privacy.realtime_audio` and `privacy.realtime_audio_unaddressed`; without them the route is blocked (`no_opt_in`).

1. **The robot opens the conversation.** The first utterance passes the robot's own gates as today: wake word or voice at a face, and the music and radio rules. Nothing streams before that.
2. **While the conversation is open, the robot checks each new speech segment.** A segment goes to the service only when a face looks at the robot and no music plays. In place of a segment that fails, the robot sends silence, so the service's turn finder keeps its time and no sound of that segment leaves the robot. The reason is the robot test of 2026-11-09, where the robot answered a private conversation. What passes goes through the existing send gate and within `daily_upload_budget_s`. The robot's own voice is held back by the echo guard as in today's server turns.
3. **The service finds turn ends and interruptions.** Its turn finder ends a turn. While the person talks over a reply, the service lowers it and holds it; when it decides the person took the turn, `cut` comes with the new answer (`start` and its sound, no pause between), and the robot stops the old reply at once and plays the new answer whole. When it decides the speech was not a new turn, the held reply goes on. The robot never cancels a reply the service cut (step 9c).
4. **The service says what is not for the robot.** For a turn that passed the robot's check and that it judges not meant for the robot (people talking to each other, a television, a phone call), it sends `not_for_me` and answers nothing. The robot shows nothing and says nothing.
5. **The robot gives what it knows.** Who faces it, whether the radio or music plays, whether the robot is speaking: as `situation` data with each change. The service uses it for `not_for_me`; it never makes it an answer.
6. **The robot closes the conversation:** after a silence, on a stop word, when music starts, or when it sleeps. Stop words act on the robot at once, without waiting for the service: a reply that plays stops too. Then the microphone stream stops and the robot asks the service to forget the conversation (`forget`).
7. **While the conversation is closed, the WebSocket stays open without microphone audio.** So the robot can speak a reminder (`text` or `say`) at any time. A reminder alone does not open the microphone stream: the next utterance passes step 1.

### The route

A voice service is an `llm_routes` entry with `kind: realtime` and a new value `protocol: voice_service`:

```yaml
# accepted by the schema since step 9d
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
- **Certificates.** The service usually makes its own certificate. The robot trusts that one certificate and nothing else: the route's `certificate` (step 8b, below). Certificate checking is never switched off.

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

### Two tones: the person's and the robot's

- **The person's tone.** The emotions that the service hears in the person's voice come in `heard` as `emotions`. They become the appraisal events `speech.tone.<label>` (SPEC 7), as the tone tool's labels do today. An emotion with no matching label in `tone_labels` gives no event. The tone tool is not offered on this route.
- **The robot's tone.** Each `passage` carries the `emotion` of the reply. That is the tone of the robot: a table in the configuration maps it straight to the face and the body. It never becomes a `speech.tone` event, otherwise the robot would react to its own voice as if it were the person's. An emotion that the table does not name moves nothing.

### Additions to `/v1/live`

All of them are optional. A client that sends none of them gets today's behaviour.

| Client sends | Meaning |
| --- | --- |
| `hello` with `"character"` | The robot's persona, body and safety rules, above |
| `hello` with `"not_for_me": true` | The service may judge a turn not meant for the client and answer it with `not_for_me` |
| `{"type": "situation", "text"}` | What is true now: who is present, what is visible, the robot's name and mood, whether music plays. Data, never instructions. The latest one replaces the one before |
| `{"type": "text", "text", "language"}` | A turn given as text, such as a robot-initiated event. It is answered at once |
| `{"type": "say", "text", "language", "emotion"}` | Speak this line as given, as `POST /v1/say` does. Not remembered. The robot also records its saved lines with it |
| `{"type": "forget"}` | Drop the session's conversation now |

| Service sends | Meaning |
| --- | --- |
| `ready` with `"version"` and `"features"` | What this service can do. The robot needs all six of `character`, `situation`, `say`, `text`, `forget` and `not_for_me` there (others may follow), otherwise it closes the connection and reports `service_too_old` before any audio goes, with only `hello` sent |
| `ready` with `"llm_local"` | Whether the language models behind the voice and the helper run on this machine or the home network |
| `ready` with `"voice"` | The name of the active voice, so the robot records its saved lines again after a change |
| `{"type": "heard", "text", "language", "emotions"}` | The transcript of the turn the service found, and the emotions it heard in the person's voice |
| `{"type": "not_for_me"}` | The turn was not for the robot. Nothing is answered |

`stop`, `cut`, `tool_call`, `tool_result`, `tool_cancel`, `passage`, `filler` and `end` keep their meaning.

### The codec: `realtime/voice_service_wire.py`

`VoiceServiceWire` follows the `Wire` contract of `realtime/wire.py`: stateful, one instance per session, no socket, thread or clock, and no logging.

| The route sends | The codec sends |
| --- | --- |
| First `session.update` | `hello`: rates, language, session id, `character`, `not_for_me`, the skill packs as `skills` (`name`, `description`, `content`), the update's function tools as `tools`, nested as `{type: function, function: {name, description, parameters}}`. An empty list is left out. Each tool or skill that breaks a rule of the service's `Registration` is left out and counted: more than 32 of either, a bad name, a name used twice across tools and skills, a skill description outside 1 to 200 characters, a tool description over 1000, or a chat template marker. The size is the sum of the skill content lengths plus the length of the JSON of the nested tools, at most 16,000: tools are taken first, then skills in order, and an entry that does not fit is left out while a later smaller one can still go |
| Later `session.update` | Nothing |
| `session.situation` (a new client event) | `situation`, cut to 4000 characters, only when its text changed. Before `ready` the latest is kept and goes right before the first message after `ready` |
| `input_audio_buffer.append` | The PCM as one binary message. Before `ready` it is dropped |
| `input_audio_buffer.commit` | Nothing: the service ends the turns |
| `conversation.item.create` with `input_text` | `text` at the next `response.create` |
| `conversation.item.create` with `function_call_output` | `tool_result` at once, with `call_id` and the output as `content`, cut to 16,000 characters. A result for an unknown, answered, cancelled or stopped call sends nothing and is counted |
| `response.create` | The kept text items as one `text`, joined by a newline, without `language` (`hello` fixed it). With no kept text, more than 2000 characters, or no language in `hello`, a local server error that names the request's `event_id`. Its `response.created` comes with the service's `start` of kind `text`. A continuation (see `tool_call`) is dropped, and what the service still says of its reply is dropped until its `end` or `cut` |
| `response.create` with no kept text after a `tool_call` | Nothing to the service. Locally `response.created` and what the continuation holds, up to and with its first `response.done`. When nothing is held yet, the response stays open and the service's next messages go to it directly. What is held after that `response.done` (after another call) waits for the next `response.create`. When the continuation was cut, or a `response.cancel` dropped it before the route asked, one `response.create` gives `response.created` and a cancelled `response.done`, with no error. A dropped reply that then ends with `end`, not `cut`, and a continuation that a new spoken `start` dropped leave nothing to answer: `no_text` (a `start` of kind `text` or `say`: see below) |
| `response.create` with `say` (`{text, emotion}`, voice-service codec only) | `say` with exactly the line's `text`, and its `emotion` only when given, never `language`. A blank line (`no_text`), one over 6000 characters (`text_too_long`) or no language in `hello` (`no_language`) is a local server error that names the request's `event_id`. The kept texts, a continuation and a pending cancelled answer stay as they were. Its `response.created` comes with the service's `start` of kind `say`. Texts and says wait in one list in the order asked; before `ready` they are kept and go in that order |
| `session.forget` (a new client event, voice-service codec only) | `forget`. Before `ready` it is kept, several as one, and goes first, before the situation, texts and says. Locally at once: the open response ends cancelled, each waiting text and say ends with `response.created` and a cancelled `response.done`, and the kept texts, `heard`, situation and calls are dropped (a late tool result sends nothing, counted; the same situation goes again). A continuation is dropped, and the next `response.create` with no kept text gives `response.created` and a cancelled `response.done` once. What the route asks for after it goes at once |
| `response.cancel` | `stop`, only when it names the open response or none, or names none while a text or say waits. The open response ends at once, cancelled, and what the service still sends of it is dropped until its `cut` or `end`. Each waiting text and say ends locally with `response.created` and a cancelled `response.done`, since `stop` drops them on the service too. While a continuation waits, a cancel that names no response or the response that the call ended also sends `stop`: the continuation and its calls are dropped, and the old reply's later messages are dropped until its `end` or `cut`. A cancel that names another response sends nothing |
| `conversation.item.delete` | A local ack marked `emulated` |
| `conversation.item.truncate` | Nothing; a local ack marked `emulated`. The service counts what was heard itself |

| The service sends | The codec gives the route |
| --- | --- |
| `ready` | `session.updated` with the play rate, the active voice, `version`, `features` and `llm_local` (false when missing) |
| `state`, `hearing` included | Nothing. A `speech_started` on `hearing` would cut the robot's reply on a cough |
| `heard` | Nothing yet. The latest is kept for the turn's `start`, a second one replaces the first |
| `not_for_me` | One event without words for the route. The kept `heard` is dropped, nothing is answered, and an open reply goes on |
| `start` of a spoken turn | One new input item: `speech_started` without a position, `speech_stopped` at the milliseconds of sound sent, the completed input transcript of the kept `heard` with the person's emotions, then `response.created`. `RealtimeInput.claim` needs the stop before it judges the answer. A response still open ends first, cancelled |
| `start` of kind `text` or `say` | `response.created` for the oldest waiting entry of that kind. Older waiting entries of the other kind end first with `response.created` and a cancelled `response.done`. With none of that kind waiting, it and its sound are dropped until its `end` or `cut` |
| Any new `start`, spoken, text or say | Also drops a continuation: no held sound of the old reply reaches the route. After a `start` of kind `text` or `say` drops one, the next `response.create` with no kept text gives `response.created` and a cancelled `response.done` once; after a spoken one it gives `no_text` |
| Binary sound | Audio deltas of the open response |
| `passage` | The reply transcript, and the robot's tone for the face and body table, never a `speech.tone` event |
| `filler` | Nothing for the event. Its sound plays and is never reply text |
| `tool_call` | For the open response: the end of its output (final transcript, `response.output_audio.done`), one function call with the arguments as JSON text and its own item id, and `response.done` completed. The route sends the result after `response.done` and asks for a new response, while the service keeps its reply open across the call: what the service sends next is the continuation, held in order for the route's next `response.create`. A continuation can hold another `tool_call`. For a dropped reply or with no open response: nothing, counted |
| `tool_cancel` | Nothing. The codec forgets the call, so a late result is dropped |
| `end`, `cut` | `response.done`, completed or cancelled. After a `tool_call` an `end` is held for the continuation, and a `cut` drops what the continuation held |
| Binary sound, `passage`, null-status `error` after a `tool_call` | Held for the continuation, in order |
| `error` | A server error with its status as the code, never its `detail`. It names the newest waiting text's `event_id` for 422 and 503 and the oldest for other statuses, none when no text waits. With a null status it fails the open response. With status 404 (a tool result nobody waits for) nothing, counted; the waiting texts stay. A waiting say counts as a waiting text |
| Anything but `ready` between the send of `forget` and its `forgotten` | Nothing, counted: binary sound, `start`, `heard`, `not_for_me`, `tool_call`, `cut`, `error` and the others. With two forgets in flight, until the second `forgotten`. A malformed frame is still malformed. The `speech_stopped` milliseconds still count all sound sent since `ready` |
| `forgotten` | For the last forget in flight, one event without words for the route (`voice_service.forgotten`). One nobody asked for is counted, with no event |
| `looking_up`, anything unknown | Counted and ignored |

- **Binary frames are new to the client.** The client sends a codec's bytes as binary messages and its dicts as JSON text, and hands binary frames to the codec as bytes. `OpenAIWire` and `GeminiWire` do not change.

### The client: `RealtimeClient` on a `voice_service` route (step 8a)

- **The route.** `protocol: voice_service` on a `kind: realtime` route with an `http(s)` `base_url` with a host (a path prefix is allowed), with no query, fragment or user info. The session address is `base_url` + `/v1/live`, `https` read as `wss` and `http` as `ws`. It always uses `DirectSession`: the key goes as `Authorization: Bearer` to the route's own origin only, no redirect is followed and the platform identifier is never sent.
- **One codec per session.** Each session gets a new `VoiceServiceWire` with the conversation id the client was given (since step 9b the route's, below; a client given none, as the route check, makes a random one of its own), the same across that client's sessions, never logged, reported, in a repr or in the prompts ring. Binary messages and audio never enter the prompts ring. There is no fallback or reopen update, and an `error` before `ready` ends the connect at once (`server_error`).
- **Checks on `ready`, before the owner hears of it and before any audio.** All six features above, else `service_too_old`; with `privacy.pseudonyms_to_cloud` on, `llm_local: true`, else `pseudonyms`. Either closes the socket with only `hello` sent. A service whose `llm_local` is not true counts as not local from then on, whatever its host.
- **The snapshot** holds the audio bytes sent and received, the codec's counts and the service's `version`, `voice`, `features` and `llm_local`: texts cut to 64 characters, at most 32 features; None or empty for the other protocols.
- **The voice of `voice.provider: voice_service`.** Since step 9d the route is the robot's voice with that provider (below); with `cloud` it is a wrong pair (`no_route`). The `voice.route` choices list it, the web UI's voice switch offers no choice for it and shows `custom` while it is the voice, and the voice preview refuses it before anything is sent. The realtime check has its own form (step 8c, below).
- The service reports no token count, so the route charges its estimate, as for any server without usage.

### The certificate of a `voice_service` route (step 8b)

- **Stored whole in the route.** `certificate` on an `llm_routes` entry, empty by default, holds the service's own certificate as PEM text: exactly one certificate that `ssl` loads, at most 16,384 characters, never a private key (a text with one is refused). Only a `protocol: voice_service` route with an `https` `base_url` takes one. No error message holds the text.
- **The only trust.** With a stored certificate the connection trusts that certificate and nothing else, with the certificate, its dates and the host name checked against its names and addresses; a self-signed, non-CA certificate as `voice_service/tls.py` makes is its own anchor. With an empty one the system's certificates are trusted, as before. Certificate checking is never switched off, and the robot never accepts, stores or replaces a certificate by itself.
- **`certificate_refused`.** Another certificate with the same names, the right one on an address it does not name, an expired one, or a self-made one with nothing stored ends the connect with `certificate_refused`, during the TLS handshake: the server gets no HTTP request, so no key and no `hello`. Other protocols keep `connect_failed`.
- **The admin.** On a route with a key, adding, changing or removing the certificate needs the admin, like a new address: the approval covers exactly that certificate (by its SHA-256). A route without a certificate is approved as before.
- **Never shown.** The text is in no log line, repr, client snapshot, debug report or web UI list: the snapshot has `tls.fingerprint`, the SHA-256 of the stored certificate as capital hex pairs with colons (as `tls.py` writes it), or None; the web UI shows only whether one is set, cannot write one, and keeps it when another field of the route is edited.

### The realtime check of a `voice_service` route (step 8c)

- **Hello and ready only.** The check builds the runtime's `RealtimeClient` over `DirectSession`, whatever provider is passed, connects to `/v1/live`, sends only `hello` (no audio, text, `say` or situation), waits for `ready` and closes. No text turn, item delete or first-audio step runs, and no tokens are charged. The refusals before anything is sent (not a realtime route, an unreadable key, a spent budget, no realtime extra) are as for any realtime route.
- **The result.** `connected`, with `setup_ms` the time to `ready`, or `session_failed` with the client's reason in `failure`: `service_too_old`, `pseudonyms`, `connect_failed`, `certificate_refused`, and so on.
- **The service's facts.** The report adds `service_version`, `service_voice`, `service_features` and `service_llm_local` from the client's snapshot, also after `service_too_old` or `pseudonyms`, and `certificate_sha256` (`tls.fingerprint`), also when the connect failed. All are None on other protocols; a report stored before still loads. `roboemot realtime check` prints them for this route and leaves out the lines that mean nothing here.
- **The language.** `hello` fixes the conversation's language also for text input, so `session.update` for a `voice_service` route always carries the transcription language (`transcription_language`, else `conversation.language`).

### How a turn of the service settles the robot's segments (step 9a)

The robot streams each speech segment that passes its gates. With other servers each segment is owed one server turn; the service instead joins segments, answers `not_for_me` and then nothing, and says nothing for a cough. So on a `voice_service` route the robot's bookkeeping follows the service's turns (`RealtimeInput`), and the Gemini and OpenAI routes keep theirs.

- **The provider.** `decide()` knows `voice_service` (selectable since step 9d): realtime on, direct mode, audio input, server turns, the `server_gates` gate, no local voice, no fallback, through `voice.route` only when its protocol is `voice_service`, else no route. The route is blocked `no_opt_in` while either audio opt-in is off, also one turned off while the session is open; it never falls back to robot turns.
- **No closing silence.** A close or a cut sends none: the service ends its turns itself, and a fixed silence split sentences the person went on with.
- **A turn settles every ended segment.** The `response.created` of a spoken turn goes to all ended segments of the session that no turn settled yet: the newest gets the transcript and the answer; each older one ends joined, its words are in that turn and handed off once. When the newest was cut or cancelled, the answer is a fragment and nobody gets it. A segment still streaming waits for the next turn; when it is the only one waiting, the answer is held and judged when it ends.
- **`not_for_me` and errors.** `not_for_me` ends the ended segments with no answer. A server error that names no event, while no reply is open, ends them as not answered, and the did-not-get-it cue shows.
- **A cough.** With no reply, the segments end unanswered `transcript_timeout_s` after the newest one ended. The session is not reset: the service keeps no buffer of the robot's audio.
- **Long speech.** The wait of every segment counts from the end of the newest segment of the session, and never ends while one still streams. So a long speech of many segments with one answer at its end ends no early segment with the did-not-get-it cue or a local decode; the listener waits for the input to settle each segment, not for a deadline of its own.
- **Settled is final.** A settled segment takes no later speech start, transcript or response, and no longer holds back the robot's own requests.
- **The listener.** Joined, `not_for_me` and unanswered segments end with no answer, no local decode and no did-not-get-it cue; a listening cue that began ends without a sound. Each kind has its own counter without words in the listener's `realtime_audio` report: `segments_joined`, `segments_not_for_me`, `segments_unanswered`.

### One conversation, forget and silence on the route (step 9b part 1)

What the listener (part 2) needs to hold a whole conversation. Since part 2 the listener calls them; OpenAI, Gemini and platform routes are unchanged.

- **The route owns the conversation id.** `RealtimeRoute` makes it once and passes it to every `RealtimeClient` it builds, so every connect's `hello` carries the same id and a lost connection goes on with the same conversation. A client built with none (the route check) makes a random one of its own. The id is in no log line, repr, report or prompts ring entry.
- **Forget until forgotten.** The route's `forget()` never blocks and works from any thread. On an open session it sends `session.forget`; the forget stays open until `forgotten` comes from the session it was last sent on, and an older session's `forgotten` never closes it. The client hands `forgotten` to the route like `not_for_me`; other unknown events are still dropped.
- **When a forget is repeated.** While a forget is open, every new session (after a lost connection, a reset, sleep or a close) sends `session.forget` first, before any audio, text, line or situation. With none open a connect sends none. Two forgets before one `forgotten` are one open forget.
- **Silence.** `RealtimeInput.silence(samples)` sends zero-valued audio of that length in order with the stream pieces, through its own send path beside `stream_audio`. The stream gate holds and asleep stops it; the robot's speech and a turn in flight do not. Silence does not use the upload budget, sends no `session.update` and opens no stream. Without a session it is dropped, not kept, and at most a fixed number wait while the connection is slow.
- **End all streams.** `RealtimeInput.end_streams()` cuts an open stream and ends each one no turn settled unanswered, at once: the robot's own requests no longer wait, the session is not reset, and a stream opened afterwards waits for its own turn. Speech not sent yet ends too: an opening that waits for a connect, and an opening or a piece still queued, send nothing (the streams' epoch moves on), so no audio of a stream opened before the end goes after it, also after a forget.
- **Waiting for a connect.** `open_stream` with a deadline waits for a connect in flight until the deadline less `connect_wait_reserve_s`; later, or with no connect, the stream is refused with nothing sent. Without a deadline it is as before. A speech start starts the connect on speech for this provider too, while `wants` and `would_want` stay false (server turns).

### The listener opens and closes a conversation (step 9b part 2)

The listener uses part 1 when the decided voice is `voice_service`; local and cloud paths are unchanged. No new setting: the times are the existing `voice.fastpath` ones.

- **Closed.** No microphone sound leaves. A segment is decided on the robot as today; when the wake gate addresses it, the conversation opens and the segment's buffered sound goes as one `open_stream` with a deadline (`transcript_timeout_s`), with no burst and no commit. The local text never goes to a chat route.
- **Opening fails** (no session in time, `upload_budget`, asleep): the did-not-get-it cue, no answer, and the conversation closes again.
- **Open.** A segment streams only while a face looks at the robot and no music or radio plays, whatever `server_gates` lists. A segment that fails is decided locally at its end: with the wake word its sound goes as in the opening; without it, it is dropped with no cue.
- **The audio clock.** Each interval of microphone time is sent exactly once, as speech or as silence. Silence trails the microphone by the end-of-speech and pre-roll time, waits while a segment's decision is open, and starts only after the first opening has gone. A segment that goes sends only its own sound, from its pre-roll, with every sample as heard; the time before it, also while the opening still waits for its session, goes as silence, so the sound of a failed segment never goes.
- **Closing.** After `addressed_window_s` from the last answer or the robot's speech end, never while a segment, an answer, a turn or the robot's speech is in progress or waiting. Music or radio stops the sound at once and cuts an open segment; segments already ended still get their answer, then the close, once no turn is held and the robot no longer speaks (a forget sooner would cancel the reply). A stop word closes it: the barge-in spotter over the robot's speech, or the service's transcript in silence, where a text with only a stop word gets no answer. Sleep, a nap, or a change of provider, route or opt-in close it at once. Every close ends the streams (`end_streams`, waiting silence is dropped), sends one `forget` and closes the wake gate's window.
- **Report.** The listener's report has `conversation`: open or not, the opens, the closes per reason (`window`, `music`, `stop`, `sleep`, `nap`, `config`, `unsent`) and the dropped segments. No words, audio or ids.

### Follow the service when a person talks over a reply (step 9c part 1)

On a `voice_service` session the service alone decides what happens to the robot's reply when a person talks over it. OpenAI, Gemini and platform routes are unchanged; no new setting.

- **A segment over the reply.** `open_stream(..., playback=True)` opens while a realtime turn holds the input and while the robot speaks; both opt-ins, asleep, the gate, the session and the upload budget are still checked. Without `playback` nothing changes.
- **The hold.** While a segment of the session streams, or an ended one is not settled, the reply's stall watchdog, its first-event wait and the wait of a request in order (`wait_in_order`) do not run, and the route expires nothing; they count again, whole, from the moment no segment waits (the last segment's settling), also for a hold that began and ended within one wait. A reply that stalls with no segment waiting ends as before. A held reply that goes on (`not_for_me`, or no event) plays to its end as one turn: one history entry, no retry, no fallback line, no sorry clip.
- **The cut.** An unrequested cancelled `response.done` on the session, and a new spoken answer while a turn's reply began, mark that turn interrupted on the client thread before the new answer is offered, whatever the segment's `playback` says, and stop the robot's speech there: no sound of the old reply plays, and every sound of the new answer plays, also one that comes at once. The old turn ends at once, as after a barge-in: a tool of it that still runs does not hold the new answer back, and its late result does nothing. The new answer is the next turn and is never cancelled; the robot sends no `response.cancel` (so no `stop`), also during a tool run or for a reply asked for as a text. A cut before any sound ends the old turn without a reply.
- **History.** History and the live transcript keep only what played of the old reply, marked interrupted.
- **Tool results** go to the service at once while a segment is open or unsettled; the request for the rest of the reply may wait (`busy`), but never resets the session.
- **The robot's own cancels** (a stop word, a skip) work as before.

### Stream a sentence said over the reply (step 9c part 2)

The listener and the barge-in use part 1 while the decided voice is `voice_service` and its conversation is open. With the conversation closed, and on every other route, a barge-in behaves as before. No new setting.

- **The hand-over.** After the barge-in's echo guard, own-sound check and `sustain_ms`, its cut-off point goes to the conversation instead of cutting the robot: `stream_playback` takes it when the conversation is open and the input's checks for a stream over the reply pass. With no session or no upload budget it is refused and the barge-in cuts the robot locally, as before. The robot gets no `prepare`, `stop` or `interrupt`, and the robot sends no `response.cancel`: the service decides about the reply.
- **A segment of the conversation.** The speech is a segment like any other of the conversation: `CONVERSATION_GATES` decide it at its start, on the muted sound direction (the attended face must look at the robot; no data fails). It streams as `open_stream(..., playback=True)` from the barge-in's pre-roll. Its sound comes from the listener's own buffer, so every sample goes once and in order. While the robot speaks, the silence trails the clock by the barge-in's pre-roll, `sustain_ms` and `sustain_gap_ms` as well, so the sentence's start has not gone as silence when it is handed over. After the hand-over the sound goes live as it is heard. The robot's speech ending and `duck.confirm_ms` neither end nor restart it, and it is never dropped as unconfirmed.
- **The duck.** The robot's voice stays low for the whole segment, also past `duck.max_episode_s`, and comes back to full gain when the segment ends, whatever the service decides (a murmur or a cough waits for no service event).
- **A segment that fails** (no attended face looking, a detector that is off, no data) sends no microphone sound and is not decided on the robot. The robot plays its reply to the end, the voice comes back to full gain at once, and that talk never cuts the robot while it goes on (owner decision 2026-12-25). The robot cannot tell who talks, so the block holds only for that talk: a pause of `voice.vad.end_silence_ms` (the one that ends the listener's segment) ends it, and new speech over the reply is a new segment with its own onset, its own `sustain_ms` and its own checks. One that passes goes to the service whole and exactly once, with its first words; one that fails again sends nothing and the robot plays on. This holds any number of times in one reply, so somebody else or a television talking first does not keep a person who looks at the robot from interrupting it. The stop word still silences the robot at once.
- **The stop word** before, during and after such a segment silences the robot at once, ends the segment's stream and closes the conversation.
- **Cues.** The listening cue of such a segment never starts over the robot's voice. `not_for_me`, a murmur or a cough give no did-not-get-it cue. An answered segment counts for the conversation's window.
- **Report.** The barge-in's `barge_ins` counts these segments as `service_streams`, and those the checks withheld as `service_withheld`, apart from the cuts and the false barge-ins. No words, audio or ids.

### Select the voice service (step 9d)

`voice.provider: voice_service` is a setting like `local` and `cloud`; both keys need a restart. The pair rules are those of the settings section above. Saved settings of the web UI keep the provider across a restart.

- **What each blocked reason means** (the Routes tab's session status and the debug report):

  | Reason | Meaning |
  | --- | --- |
  | `off` | The provider is `local`: no realtime route runs |
  | `no_route` | `voice.route` is empty, names no `kind: realtime` route, or names a route of the wrong protocol for the provider |
  | `no_opt_in` | `privacy.realtime_audio` or, for `voice_service`, `privacy.realtime_audio_unaddressed` is off; the service never runs as robot turns in its place |
  | `no_extra` | The `realtime` extra (`websockets`) is not installed |
  | `provider` | No session provider for the route's mode |
  | `pseudonyms` | `privacy.pseudonyms_to_cloud` is on and the service is not local (its host, or `llm_local` not true) |
  | `budget` | The route's `daily_token_budget` is spent |
  | `character` | The robot's character does not fit the service: the safety block is over 4000 characters, or the persona is empty (step 10, below) |
  | `unavailable` | The route's link is offline; the robot waits for it in the background |

- **A refusal that a retry soon cannot fix.** After `certificate_refused` or `service_too_old` each next attempt waits the longest interval of the `connectivity.network` backoff (`probe_max_s`) and the retries never stop; a changed route (also only a new certificate or key on the same address), or a restart, is tried at once: neither that wait nor the network backoff holds it, while a save of another setting ends neither. The reason stays in the session status and the debug report, and the log warns once, not at each attempt.
- **What leaves the robot.** Nothing while the route is blocked (no connection, no sound, no chat request), and no microphone sound while either opt-in is off. With the route up: `hello` (rates, language, the conversation id, the character, the skill packs and tools), `situation`, the robot's texts and lines, `forget`, tool results, and, only while a conversation is open, the sound of the segments that pass the robot's checks with silence in place of the others. The key goes as a bearer to the route's own origin only.
- **With the route blocked, unreachable or lost**, recognized words reach no chat route and Piper stays silent; the cue of a cloud voice that cannot answer shows.

### The robot's character and situation reach the service (step 10 part 1)

A `voice_service` route speaks as the robot and knows its surroundings. OpenAI, Gemini, the platform route and local voice send what they sent before. No new setting.

- **The character.** Each `hello` carries `character`, built by `llm.prompt.service_character` from the same parts as the system prompt:

  | Field | Holds |
  | --- | --- |
  | `persona` | The persona prompt, the register fragment, the name line (with the extra names), the vocabulary rule and both sentence limits |
  | `body` | `persona.body_prompt` |
  | `safety` | `SAFETY_RULES` then `safety.extra_prompt_rules` |

  No tone or skip rule, no mood tag rule and no language rule goes in: the service has its own language (fixed by `hello`) and its own tones.
- **The service's limits.** `PERSONA_MAX_CHARS` (4000, at least 1), `BODY_MAX_CHARS` (2000) and `SAFETY_MAX_CHARS` (4000) sit next to the other wire limits in `realtime/voice_service_wire.py`. Chat template markers are removed from every part. A persona over its limit loses the end of its persona prompt only, cut at a line end, else at a sentence end: the register fragment, the name line, the vocabulary rule and the sentence limits stay whole after it. A body over its limit is cut the same way. Each cut logs one warning that names the setting (`persona.prompt`, `persona.body_prompt`) and the lengths, never the text. Every shipped personality preset with every register fits without a cut.
- **Blocked, not cut.** A safety block over its limit, or a persona with nothing left, blocks the route (`character`, shown in the session status and the debug report): no connection opens and nothing is sent. Safety rules are never cut.
- **The situation.** What is true now, as labelled, quoted data without any instruction (`llm.prompt.service_situation`): the mood, quiet hours while they apply, the robot's own radio station, the person summary and the scene summary, in the data form and caps of `build_messages`, at most 4000 characters. A part that does not fit has its value cut before it is quoted, so a quoted value is never split; a part with no room left is left out. The conversation worker builds it on its loop for that moment, never from an older one, so it never tells of a person who left.
- **When it goes.** As `situation`, right before the sound or text it belongs to: at a stream's opening (the first segment of a conversation and each later one, also on a new session after a lost connection), sent by the route between the opening's `session.update` and its first sound, and right before a text the robot sends (`RealtimeRoute.send_situation`). Both go through the send gate: none while the route is blocked or closed, and at no other time. The codec sends a text only when it changed on that session. A greeting with `profile=False` leaves the person summary out; with `privacy.pseudonyms_to_cloud` the route is refused before any personal text goes, so `hello` holds no person summary.
- **Never late audio.** A stream's opening waits for the situation at most `SITUATION_WAIT_S` (0.2 s, on the stream thread): when it is late or a summary source raises, the sound goes without a new situation and the worker's `situations_late` or `situations_failed` counts it. The audio thread never waits.
- **A changed character waits for a closed conversation.** While idle, the worker asks the route (`RealtimeRoute.renew_character`) to compare the character with the one the session's `hello` carried. A change of persona, name, register or safety opens a new session with the same conversation id only when no conversation is open (a stream opened it, `forget` closed it), no reply plays, no turn holds the input, no request is in flight and no segment waits; it never interrupts an open conversation. Several changes give one new session; a change that gives the same character, or a register that changes and changes back, gives none (`character_renewals` counts the renewals).
- **Token budget.** No per-response instructions are built for a `voice_service` turn (they are ''). The budget is charged for the character once per session (when the session is stored), for the situation when its text changed and it is sent (`situations_sent`), and for the text.
- **Never shown.** Neither the character nor the situation is in a log line, a repr or the debug report (sizes and counts only). The Live tab's prompt list shows them only under the existing show-prompts switch.

### Fixed lines as `say`, and a waiting text never costs a person their answer (CDR-0046)

OpenAI, Gemini, the platform route and the local voice send and do what they did before, also for fixed lines and for a server answer during a robot turn. No new setting.

- **Fixed lines.** On a `voice_service` route each fixed line (the offline line from `say_line`, a spoken fallback, the confirmation question and replies of `_speak_lines`) goes as `response.create` with `say` (`RealtimeRoute.request(say=...)`, `ResponseRun.run(say=...)`): the service gets `say` with exactly the line's text, quotes, line breaks and accents included, and no instructions, situation, language rule or emotion. The audio job, the barge-in cut, the pending confirmation question (only once its line's audio plays), the refusal handling (a line the service refuses or leaves silent is not said twice) and the budget (charged once, for the line's text) are unchanged.
- **A text or line that waits.** A robot text (an event turn) waits from the start of its turn until its own `response.created`; a fixed line waits from its `say` until then. While it waits it holds nothing of the worker: not the realtime lock, not the active turn, not the slot of the worker's queue, not the audio input. The service's answer to a person who speaks meanwhile, or whose segment ended just before with no start yet, is a turn of its own: it plays at once and whole, its words join the history, and the robot sends no `stop` and no second request.
- **Back in line.** The waiting text's `start` puts it back in the queue as its next item, behind the answers whose start came first. Its audio is kept meanwhile and plays after what plays, nothing lost; its turn then ends as usual, an event's future is True at its first audio, the text went once, and the history holds the turns in the order spoken. A second and a third spoken turn before the start work the same way. A person who talks over their answer cuts only that answer, never the waiting text.
- **No wait runs out while the service is busy.** While a segment waits, a person's answer is made, waits or plays, or the robot plays a reply, neither the first-event wait (`first_token_timeout_s`), nor the stall wait, nor `announce_timeout_s` runs out, also for a busy time longer than them. After it each wait counts whole: a service that never starts the text ends its turn, and the announcer falls back. A segment ending in `not_for_me` lets the text play.
- **No clock of the client.** On a `voice_service` session the realtime client arms no response watchdog for a `text` or `say` (it would close the socket as `stall` after `first_token_timeout_s` while the text waits behind a segment, also when the service sends nothing meanwhile). The worker's response run bounds that wait and the reply's stalls, paused while the service is busy. The other protocols keep the client's watchdog.
- **A text that started** works as before: a person who talks over it cuts it, and the new answer is the next turn. The robot follows the service here: the service cuts the text it speaks, and the robot does not keep or replay the rest of it.
- **Stop and forget.** Right before the robot sends `stop` (any `response.cancel`) or `forget` on the session, the route tells the worker (`service_stop`), and each waiting text or line ends at once: its turn stops, an event's future is False, and nothing of it plays later. The stop keyword while a text or line waits and no turn is active does the same: the worker's `interrupt` sends `stop`, every waiting turn ends at once, and the next person is answered. `stop` is global on the wire: giving up a waiting text never sends `stop` while a person's answer is made or plays.
- **A lost connection** while a text waits ends its turn as before; a late start never gives its audio to another turn.

### Privacy

- **Both opt-ins.** The audio leaves the robot although the service is in the home, and while a conversation is open it is each speech segment said while a face looks at the robot and no music plays, also when the words are not for the robot. So the provider needs `privacy.realtime_audio` and `privacy.realtime_audio_unaddressed`, both admin opt-ins. Their consent text names the service's host and says just this.
- **What never leaves:** a speech segment that fails the check (silence goes in its place), and any microphone audio while the conversation is closed, although the WebSocket stays open.
- **What the service gets:** the audio of the segments that pass, the character, the skill packs, the situation (profile and scene summaries) and tool results. It never gets pictures, embeddings or registry ids.
- **What it keeps:** the conversation, in memory only, for `SESSION_MINUTES` (30 minutes) without use. The robot's route makes one random session id, never logs it, and sends `forget` when the conversation ends or the robot goes to sleep, again in each new session until the service says `forgotten`.
- **A home address does not mean the text stays home.** The service sends transcripts to its `LLM_URL`, and lookups to its `INFO_LLM_URL`, which can be in the cloud. `llm_local` in `ready` says so. When it is false or missing, the robot treats the route as not local: the web UI says it, and with `privacy.pseudonyms_to_cloud` on the route is refused (`pseudonyms`) before any audio or personal text is sent. So `hello` carries no personal text, and the first `situation` goes only after `ready`.
- **The robot sends no helper model** (`helper_model`), so no robot key reaches the service.
- **Plain `http`** carries the key and the audio in clear on the home network. The UI and the installer warn and recommend `https`.
- **Licence.** Higgs TTS 3, the service's default voice, is for personal use and evaluation only. The setup guide and the installer say so.

### UI

- The voice provider row stays the first row of the Settings `voice` group. It shows `voice.provider` and `voice.route` and writes those two, with the opt-ins the choice needs, in one batch with one PIN. The confirmation names the host that receives the audio, says that during a conversation the robot sends what is said while a face looks at it and no music plays, also words not meant for it, and says when the service's language model is not local or not known.
- The Routes tab gets a preset for the service: protocol, port 8100 and the secret name, with the address left for the owner.
- **The Check button** opens `/v1/live`, sends `hello`, reads `ready` and closes, with no audio. It shows the version, the features, `llm_local`, the certificate's fingerprint and the time to `ready`, and refuses a service too old.
- The tone table is a Settings row of the `voice` group.
- Every new text exists in Italian and English.

### Installer

- `--voice-provider local|cloud|voice_service` replaces `--cloud-voice` and `--no-cloud-voice`.
- With `voice_service` it asks for the address and the key, then checks the service from the robot over `/v1/live` as the Check button does, before it changes anything. It shows the fingerprint of a self-made certificate for the owner to compare.
- It asks its own opt-in question for both opt-ins, which names the host that receives the audio and says what is sent during a conversation, in the same words as the web UI. `-y` never answers it, and a run without a terminal needs the flag.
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

- How the owner gets the service's certificate into the route's `certificate`, and replaces it when the service makes a new one (steps 14 and 15).
- The name and default rows of the tone table.
- The size limits of `character` and `situation`.
- The length of the silence after which the conversation closes.
- Tests:
  - The existing compatibility fixtures load, are converted, and give the same provider and route, with the old keys in `app.yaml`, in the saved web settings, or in both.
  - An old `voice.backend` of `none` or `kokoro`, or an old route name that no longer exists, does not stop the start.
  - A segment without a face that looks at the robot, or with music, reaches the service as silence.
  - A silence, a stop word, music and sleep each close the conversation. After that no microphone audio is sent, and a reminder is still spoken.
  - `emotions` in `heard` give `speech.tone` events, and the `emotion` of a `passage` gives none.
  - The `retrying` and `sorry` clips play with the service off, and are recorded again after a voice change. The `thinking` clip never plays.
  - A provider whose opt-ins are off sends nothing.
  - An unreachable service or cloud gives saved lines or cues and never Piper.
  - A `not_for_me` turn is never answered.
  - A service without the needed features is refused before any audio goes.
  - `/v1/live` without the new fields behaves as before.

## Open points

- What an older RoboEmot does with `voice.provider` and `voice.route` in `app.yaml`, where its schema refuses an unknown key.
- What the old installer flags do once they are gone: an error that names `--voice-provider`, or a converted value.

## To verify on the robot

- Time from the end of the speech to the first sound, against the platform's cloud voice.
- The private conversation of the test of 2026-11-09, held near the robot with a conversation open: no segment without a face that looks at the robot is sent, and nothing is answered.
- How often `not_for_me` is right with the radio on, with a television, and with two people talking.
- Barge-in: the robot goes silent at once, and the service remembers only what was heard.
- Playback without gaps over Wi-Fi: the service keeps about 0.2 s in reserve.
- The computer that runs the service switched off, at start and in the middle of a reply: the saved lines play or the cues show, no Piper speaks, and the service comes back by itself.
- The upload over Wi-Fi of a stream that lasts the whole conversation.
- Italian and English, with the robot's name and with the radio on.
