# Configuration guide for the robot owner

This guide covers the settings an owner is most likely to change: the cloud voice, the local
voice, the LLM routes, safety, the circadian rhythm, the privacy switches and the following of a
shown object. It ends with a troubleshooting list for the Live tab.

Every default, unit and range below comes from the configuration schema,
`packages/roboemot-core/src/roboemot/config/schema.py`. The schema is the source of truth. If this
guide and the schema disagree, the schema wins. The design is in the engineering spec,
[`docs/specs/kickoff.md`](../specs/kickoff.md) (SPEC). Each section cites the SPEC sections it
follows.

How to read the tables:

- "Needs restart" in the "What it does" column means the change applies only after RoboEmot
  restarts. Every other change applies without a restart (hot reload, within 1 s, SPEC 11A, Rules).
- "Opt-in" in the "What it does" column marks a privacy option. It is off by default, and turning
  it on needs the admin confirmation.
- `""` is an empty text value.

## Glossary

SPEC 1 (Glossary) defines the project's own terms. This list explains the technical words used
below.

| Term | Meaning |
| --- | --- |
| Admin PIN | The web UI's admin PIN. You type it to confirm a guarded change. |
| Admin confirmation | The web UI step that asks for the admin PIN before a guarded change: a privacy opt-in, a safety loosening, prompt text, a route's key or endpoint. |
| Backoff | Waiting longer after each failed attempt before trying again. |
| Hot reload | A changed setting takes effect while RoboEmot runs, with no restart. |
| Keepalive | A small message sent at fixed times to check that a connection is still alive. |
| Loopback | The robot's own address (`127.0.0.1`, `localhost`). Traffic to it never leaves the robot. |
| Mode 0600 | A file only its owner (the robot's user) can read and write. |
| Piper | The local text-to-speech program. It runs in its own process. |
| Pseudonyms | Neutral aliases (`Persona-A`, `Person-A`) sent to a cloud service instead of real names. |
| Silero | The local voice activity detector (VAD) model. |
| Socket | The network connection (a WebSocket) between the robot and the cloud voice server. |
| TLS | Encryption of a network connection (`https`, `wss`). The web UI has none (SPEC 14, M5). |
| VAD | Voice activity detection: finding where speech starts and ends in the microphone audio. |
| Vosk | The local speech recognizer. It turns speech into text on the robot. |

## Where a value lives and which one wins

SPEC 11A, Layers.

The effective configuration is a merge of layers. A later layer overrides an earlier one, key by
key. The order comes from `LAYER_ORDER` in `packages/roboemot-core/src/roboemot/config/stack.py`.

| Order | Layer | Where it lives | Who writes it |
| --- | --- | --- | --- |
| 1 (lowest) | `defaults` | The schema, plus `configs/defaults/roboemot.yaml` (it holds no values). | RoboEmot releases. |
| 2 | `manifest` | The `behaviour` block of `configs/manifests/<robot>.yaml`. | RoboEmot releases. Reachy Mini sets the default name, its name aliases, the voice pitch and a 50 Hz arbiter. |
| 3 | `preset` | `configs/presets/<name>.yaml` (`default`, `calm`, `curious`). | RoboEmot releases. You choose one with `personality`. |
| 4 | `app` | `~/.local/share/roboemot/app.yaml` on the robot (mode 0600). | The installer, and you by hand. It is kept across reinstalls. |
| 5 | `derived` | Memory only. | The library: values it computes in place of app values, such as persona traits rated by an LLM (SPEC 11A, Persona). The owner never writes it. The Settings tab shows it as a field's source layer. |
| 6 | `person` | The registry (person records). | Enrollment and the robot itself. |
| 7 (highest) | `runtime` | `~/.local/share/roboemot/webui_settings.json` (mode 0600). | The web UI **Settings** and **Routes** tabs. |

What this means in practice:

- A value saved in the web UI wins over `app.yaml`. If you edit `app.yaml` by hand and nothing
  changes, check whether the web UI holds the same key. Reset it in the web UI.
- The installer writes `app.yaml`, not the web UI file. Before it changes anything, the installer
  reads `webui_settings.json`. It stops when a saved value there would widen what leaves the robot.
  It names the key, never the value. Reset that key in the web UI and run the installer again.
- Lists of routes merge by name. An `llm_routes` entry in `app.yaml` with the same `name` as an
  entry below it replaces that entry. Other routes stay.
- The data folder is `~/.local/share/roboemot`, or `$ROBOEMOT_DATA_DIR` when that is set. `app.yaml`
  is always read from there. The `data_dir` setting cannot move it.
- A setting that no longer exists does not stop the robot. It is listed under `dropped` in
  `config/moved_settings.yaml`, and the robot ignores it in `app.yaml`, a preset and
  `webui_settings.json`. The log says `setting <path> ignored: removed from the configuration`,
  once per file. On 2026-11-16 these settings went, because no code read them:
  `motion.arbiter.source_timeout_ms`, `motion.idle.gaze_shift_interval_s`,
  `motion.idle.gaze_shift_amplitude`, the whole `mirror` section, `llm_routes[].supports_images`,
  `privacy.multimodal_frames`, `privacy.keep_enrollment_images` and `privacy.debug_recording`
  (SPEC 11A, Renamed and removed settings). On 2026-11-19 the radio's touch stop went with its
  settings `tools.radio.touch_stop` and `tools.radio.touch_stop_check_s`.

### Three ways to change a value

1. **Web UI, Settings tab** (**Impostazioni**). It mirrors every field of the schema, with its
   default, unit, range and source layer. Every edit needs the PIN. Edits go to the runtime layer
   and are saved in `webui_settings.json`. A privacy opt-in, a safety loosening and prompt text also
   need the admin confirmation (SPEC 11A, Guardrails). A safety loosening is the one edit that the
   web UI writes into `app.yaml` instead.
   The groups come in purpose order: **Safety**, **Voice and conversation**, **Behaviour and
   emotions**, **Perception**, **Motion**, **Models and privacy**, **System**, then the robot's own
   section. Each group shows the settings an owner usually changes first. Tuning settings
   (timeouts, rates, thresholds, buffer sizes) sit under a closed **Advanced** fold (**Avanzate**)
   at the end of the group. A search, **Changed only** or **Only without a value (null)** still
   finds them and opens the fold. So does a tuning setting you already changed in the web UI, or
   one you are editing and have not saved. Safety, privacy and opt-in settings are never folded. The fold changes only the page: every key, path and saved value stays the same.
2. **Installer flags** (`python scripts/install_on_robot.py ...`). They set only the installer's own
   keys in `app.yaml`: `voice.enabled`, the dev content (`--dev`) and the cloud-voice profile
   (`--cloud-voice`). A reinstall with the opposite flag removes exactly those keys. Add
   `--dry-run` to see the keys without writing anything.
3. **CLI on the robot.** `roboemot secrets set <name>` stores an API key. `roboemot config dump
   --app ~/.local/share/roboemot/app.yaml` prints the merged configuration from the files. The CLI
   does not see the values saved in the web UI. The web UI does.

To restart RoboEmot after a change that needs a restart, run `python scripts/run_on_robot.py
--restart` from the repo checkout. It asks first (`-y` skips the question), and the robot's head
moves.

## 1. Cloud voice

SPEC 4A (Installer), SPEC 8 (Realtime speech route, Non-verbal cues), SPEC 12.

### What it does

The robot answers by voice through a realtime speech server instead of its own Vosk, LLM route and
Piper pipeline. On Reachy Mini this is Pollen's server on Hugging Face (route `pollen`). The local
listener still decides who is talking to the robot. Only an utterance it accepts (an "addressed"
utterance) goes to the server.

The cloud voice is off by default. Audio leaving the robot is an admin opt-in (SPEC 12).

### Set it up with the installer

1. Create a Hugging Face access token. Sign in at https://huggingface.co, open
   https://huggingface.co/settings/tokens, select **Create new token**, then **Fine-grained**.
   Leave every write permission off: the route needs a read-only token. Copy the token; Hugging
   Face shows it only once.
2. From the repo checkout, look at the plan. It writes nothing:

   ```bash
   python scripts/install_on_robot.py --host <robot> --cloud-voice --dry-run
   ```

3. Run it:

   ```bash
   python scripts/install_on_robot.py --host <robot> --cloud-voice
   ```

   The installer asks for the token (`hf_token`) when the robot has none. It reads it without
   echo. With no token, it stops and changes nothing.

Passing `--cloud-voice` accepts the `privacy.realtime_audio` opt-in, and with it `privacy.realtime_audio_unaddressed`: once `voice.realtime_route.turns` is `server`, every speech segment the robot hears while awake can stream to the server, not only speech meant for the robot. The profile does not set `turns`, and `turns: server` has no effect while `voice.provider` is set. `-y` alone never turns the
profile on. An unattended run must say `--cloud-voice` or `--no-cloud-voice`.

A reinstall keeps a voice provider chosen in the Settings voice switch (local voice, Pollen or
another realtime route such as Gemini), whatever the flags, `-y` included. It says `Kept the voice
provider <choice> (chosen in the web UI)` and leaves the voice keys of `app.yaml` as they are. Only
`--cloud-voice` on a terminal asks `Switch the voice back to <platform>?` (default no). It lists the
saved settings first. A yes removes the voice switch's settings from `webui_settings.json`, the old
voice keys that an earlier version of the switch saved included, so `app.yaml` decides the voice
again. Other saved settings stay.

The profile needs the voice pipeline, so it keeps `voice.enabled: true`, which the installer sets.
The installer refuses `--cloud-voice` together with `--no-voice` or `--piper`, before it touches the
robot.

The profile writes these keys into `app.yaml`. The values come from `cloud_voice_config` in
`packages/roboemot-core/src/roboemot/cloud_voice.py` and from
`packages/roboemot-reachymini/src/roboemot_reachymini/cloud_voice.py`.

| Key | Value written | Default |
| --- | --- | --- |
| `llm_routes[pollen]` | `kind: realtime`, `base_url: https://pollen-robotics-reachy-mini-realtime-url.hf.space/session`, `api_key: ${secret:hf_token}`, `model: s2s` | no route |
| `voice.provider` | `cloud` | null (derived from the old keys) |
| `voice.route` | `pollen` | `""` |
| `voice.realtime_route.skip_tool` | `true` | `false` |
| `voice.realtime_route.tone_tool` | `true` | `false` |
| `voice.realtime_route.transcript_timeout_s` | `10.0` | `9.0` |
| `privacy.realtime_audio` | `true` | `false` |
| `privacy.realtime_audio_unaddressed` | `true` | `false` |
| `voice.wake_word_policy` | `never` | `unless_enrolled_in_view` |
| `voice.direction.enabled` | `true` | `true` |
| `voice.facing.enabled` | `true` | `false` |

`voice.provider` and `voice.route` decide the old voice keys: the realtime route is on through
`pollen` in `platform` mode with `input: audio`, `turns: robot` and `audio_gate: addressed`, and
`voice.backend` and `voice.fallback_backend` are `none`. An older installer wrote
`voice.realtime_route.enabled`, `route`, `mode` and `input`, `voice.backend` and
`voice.fallback_backend` instead. A reinstall with `--cloud-voice` removes the ones it recorded. One
that you wrote by hand stays in the file and has no effect while `voice.provider` is set.

The profile also skips Piper, removes a Piper virtualenv that the installer added earlier, and
deletes the local text-to-speech voice files. The step-by-step manual setup is in
[Realtime voice through Hugging Face](../realtime-voice-setup.md).

**Privacy.** With this profile, the robot listens without a wake word. The audio of every
utterance spoken while a person faces the robot and looks at it goes to the server. Phone calls
are included. The skip tool only decides whether the robot answers. By then the audio has already
left the robot.

### Verify

1. Check the route. On the robot, run `/venvs/apps_venv/bin/roboemot realtime check pollen --app
   ~/.local/share/roboemot/app.yaml --robot reachy-mini-wireless`. Or use the **Check** button on
   the web UI **Routes** tab (**Modelli**). Prefer the button: the CLI does not see values saved in
   the web UI.
2. Turn on `webui.live.enabled` on the Settings tab. It is a privacy opt-in, so it needs the admin
   confirmation. Open the **Live** tab. The status line should not say "Cloud voice down" /
   "Voce cloud non disponibile".

### Switch the voice in the web UI: Voice provider

The first row of the `voice` group on the Settings tab, **Voice provider** (**Fornitore della
voce**), picks how the robot speaks in one save:

- **Local voice**: Piper and Vosk on the robot; nothing leaves it. Greyed out while the Piper or
  Vosk models of the page language or the Piper interpreter are missing (a `--cloud-voice` install
  removes Piper; reinstall with `--piper`).
- **One choice per `kind: realtime` route.** The robot's own route (Reachy Mini: `pollen`, at its
  own address) sets the same voice as the installer's cloud-voice profile. Any other route, a route that only borrows
  that name included, runs in direct mode; a `gemini_live` route also with `turns: robot` and
  `privacy.realtime_audio_unaddressed` off. A route is greyed out while its `${secret:name}` key is missing from the
  secret store.
- **Custom**: the voice settings match no choice. Picking a choice replaces them.

Every choice writes the same 12 keys: `voice.provider`, `voice.route`, `voice.enabled`,
`voice.realtime_route.transcript_timeout_s`, `skip_tool` and `tone_tool`, `voice.backend`,
`voice.wake_word_policy`, `voice.direction.enabled`, `voice.facing.enabled`,
`privacy.realtime_audio` and `privacy.realtime_audio_unaddressed`. It does not write
`voice.realtime_route.enabled`, `route`, `mode`, `input`, `turns` and `audio_gate` or
`voice.fallback_backend`: `voice.provider` and `voice.route` decide them. Values of these keys that
are already saved stay in the file and have no effect.

The row shows the voice the robot really uses, also on a robot set up with the old keys only. It
matches a choice on the speech backends, `voice.enabled` and the two privacy opt-ins (a direct route
does not compare `realtime_audio_unaddressed`), plus the route, its mode and its input when the
choice is a route: without a provider set, `input: text` on a realtime route is a hand edit and
shows as Custom. A tuned timeout or wake policy keeps the choice; the next switch writes
it again. The opt-ins are private: until you use **Show with PIN** the row ignores them, so a local robot
with an opt-in left on shows Local, and Custom after the PIN.

Picking a choice asks for the PIN once and lists every setting that changes with its old and new
value. On a robot set up with the old keys only, `voice.provider` and `voice.route` are listed and
saved even when the value stays the same. The text names the privacy opt-ins it turns on or off, the
server that receives the audio whenever the choice sends audio, and what else is sent when
`realtime_audio_unaddressed` turns on. Then it saves all of them or none (SPEC 11A, Batch settings
save).
Restart RoboEmot afterwards.

### Go back to local voice

Pick **Local voice** in **Voice provider** (above), or:

1. Run the installer again with `--no-cloud-voice`. It removes exactly the profile keys listed above
   and keeps every other key. Add `--piper` to install Piper again; the models step fetches the
   text-to-speech voices again.
2. If the web UI holds a saved value that keeps audio leaving the robot
   (`privacy.realtime_audio: true`, `privacy.realtime_audio_unaddressed: true`,
   `voice.provider: cloud`, `voice.realtime_route.enabled: true` or
   `voice.realtime_route.input: audio`), the installer stops and names it. Reset it in the web UI
   and run the installer again. The two `voice.realtime_route` keys count only when the web UI holds
   no `voice.provider`.
3. Restart RoboEmot (`python scripts/run_on_robot.py --restart`), if the installer did not start
   it.

### The settings an owner uses: `voice.realtime_route.*`

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `voice.realtime_route.enabled` | `false` | on/off | Answer through the realtime route. When the route cannot answer, the local pipeline answers, if there is one. Needs restart. |
| `voice.realtime_route.route` | `""` | route name | The `llm_routes` entry (`kind: realtime`) to use. Needs restart. |
| `voice.realtime_route.input` | `text` | `text`, `audio` | What leaves the robot for an addressed utterance. `text` sends the local Vosk transcript. `audio` sends the utterance's audio, and the server transcribes it. `audio` needs `privacy.realtime_audio`; without it the route is blocked (`no_opt_in`). |
| `voice.realtime_route.skip_tool` | `false` | on/off | Lets the server's model stay silent for speech not meant for the robot. Examples are a phone call, people talking to each other, and TV. A skipped utterance gets no answer. Its audio still reached the server. |
| `voice.realtime_route.daily_upload_budget_s` | `1800.0` | s per day, 0 to 86400 | Microphone audio the robot may send per day. Past it, utterances go as text. The count survives a restart. |
| `voice.realtime_route.transcript_timeout_s` | `9.0` | s, 0.5 to 15 | Longest wait for the server's transcript of the audio. Past it, the robot shows the did-not-get-it cue and does not answer. |
| `voice.realtime_route.voice` | `""` | name | The server's voice. Empty uses the server's default. |

After a change of `voice.realtime_route.enabled`, `voice.realtime_route.route` or
`voice.realtime_route.mode`, restart RoboEmot (`python scripts/run_on_robot.py --restart`).

A lost session reconnects in the background. The reconnect waits longer after each failure
(backoff, `connectivity.network.*`). The status clears without waiting for the next utterance.

### Advanced: transport and decoding

On the Settings tab these keys sit under the voice group's **Advanced** fold.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `voice.realtime_route.mode` | `direct` | `direct`, `platform` | `direct` connects to the route's own URL. `platform` asks the route's `base_url` for a session first; Reachy Mini uses it. Needs restart. |
| `voice.realtime_route.audio_gate` | `addressed` | `addressed`, `server_gates` | `server_gates` is the gate of `turns: server` and must be set for it to stream. A change needs the admin. `addressed`: which audio may leave with `turns: robot`. Only an utterance the wake gate and the voice-at-face check accepted is sent. It is sent once it ended, never live. |
| `voice.realtime_route.turns` | `robot` | `robot`, `server` | Who ends a turn with audio input. `robot`: the robot decides once the utterance ended, then sends its audio in one go. `server`: the audio streams while the robot hears speech, and the server decides when the turn ends. It is faster. The wake word policy does not apply: only `server_gates` decide what streams. It needs `privacy.realtime_audio_unaddressed` and `audio_gate: server_gates`; without the opt-in it runs as `robot`. It applies at once, and a change needs the admin. The server answers on its own, so the answer starts before the transcript comes; the robot asks for nothing on top. A person who pauses and goes on gets one answer per answer the server starts: if the first is still playing, the second is dropped and its words join the first turn. An answer to a stream cut part way (the robot speaks, a gap, the budget) is dropped, never played. Turning streams off (an opt-in, robot turns, another gate) while the server's own answer plays resets the session, so that answer stops too. If no answer comes within `server_answer_wait_s`, the robot shows the did-not-get-it cue. Barge-in: when you talk over the robot, its voice drops at once, and the server's own speech detection decides whether it stops (see `voice.barge_in.duck.confirm_ms`). |
| `voice.realtime_route.server_answer_wait_s` | `5.0` | s, 1 to 30 | With `turns: server`, how long the robot waits for the server's own answer to a piece of speech. The robot's own requests wait meanwhile. Past it, a late answer is dropped and the person gets the did-not-get-it cue. |
| `voice.realtime_route.server_gates` | `[music]` | `music`, `other_speaker`, `at_face`, `facing` | With `turns: server`, the checks that decide whether a piece of speech streams at all. They decide before any audio leaves, and never again later. Nothing streams while the robot sleeps, whatever this list says. A listed gate whose detector is off keeps everything local. A change needs the admin. `music`: not while music plays. `other_speaker`: not another known person right after the last one heard. `at_face`: the voice comes from a visible face. `facing`: that face looks at the robot. An empty list streams everything the robot hears as speech. |
| `voice.realtime_route.server_gate_hold_ms` | `300.0` | ms, 0 to 2000 | With `at_face` or `facing` in `server_gates`, the speech held on the robot before those checks decide. The held audio then streams at once. |
| `voice.realtime_route.transcription_language` | `""` | language code | Language the server transcribes in. It is sent with audio input only. Empty uses `conversation.language`. |
| `voice.realtime_route.transcription_model` | `""` | model name | Transcription model sent to the server. It is sent with audio input only. Empty uses the server's default. |
| `voice.realtime_route.transcription_name_hint` | `true` | on/off | Sends the robot's name (the wake word's name) to the server as a transcription hint, so the server writes the name correctly. It is sent with audio input only, and only when the robot has a name. It is decided when the session connects, so a name that arrives later applies from the next connect. A server that refuses the hint gets the update again without it, and that endpoint gets no hint until this switch or the transcription model changes. |
| `voice.realtime_route.transcription_language_hint` | `true` | on/off | Gemini Live routes only. Tells Gemini the language it hears (`transcription_language`, else `conversation.language`), so it does not guess it. Without it, Gemini once wrote «ferma la musica» in Spanish spelling and the stop word was missed. It is sent with audio input only, and only for a language listed in `transcription_language_tags`. If Gemini closes the setup with it, the robot connects again at once without it. Only after `transcription_language_refusals` such connects in a row does it stop sending that code to that route and model, until this switch or the codes change, or RoboEmot restarts. |
| `voice.realtime_route.transcription_language_tags` | `{it: it-IT, en: en-US}` | language code to BCP-47 code | The code `transcription_language_hint` sends for each language. |
| `voice.realtime_route.transcription_language_refusals` | `2` | 1 to 10 | Connects in a row in which Gemini closed the setup with the language and accepted it without, before the robot stops sending the language. One close can be a passing server error, so a single one changes nothing. A connect that works with the language starts the count again. |
| `voice.realtime_route.conversation_span_s` | `30.0` | s, 1 to 600 | Used with `voice.realtime_route.skip_tool`. A conversation counts as in progress while the robot's last spoken answer ended at most this long ago. It also counts while a confirmation waits, or after the wake word or the name. Outside a conversation, each turn tells the server to answer only words clearly meant for the robot. |
| `voice.realtime_route.mood_instructions` | `true` | on/off | Adds the mood's voice instructions to each request. |
| `voice.realtime_route.server_silence_ms` | `600.0` | ms, 64 to 3000 | Silence that ends a turn for the server's VAD. It must be at least `voice.vad.end_silence_ms` (default 500 ms). |
| `voice.realtime_route.close_silence_ms` | `900.0` | ms, 100 to 5000 | Silence added after the utterance, so the server ends the turn at once. It must be more than `voice.realtime_route.server_silence_ms`. |
| `voice.realtime_route.local_decode_timeout_s` | `10.0` | s, 1 to 60 | Longest wait for a local Vosk decode that the robot still needs. Past it, the utterance is dropped and counted. |
| `voice.realtime_route.wake_decode_max_s` | `3.0` | s, 0.5 to 30 | For an utterance the voice-at-face check rejected, Vosk decodes only this much speech. It looks for the wake word. |
| `voice.realtime_route.prebuffer_ms` | `200.0` | ms, 0 to 2000 | Reply audio held before playback starts, against network delays. |
| `voice.realtime_route.connect_timeout_s` | `5.0` | s, 1 to 30 | Longest time to open a session: allocation, socket handshake and the server's first reply together. |
| `voice.realtime_route.send_timeout_s` | `5.0` | s, 1 to 30 | A send stuck this long closes the socket. It is also the keepalive interval and timeout. |

### Budgets

Two daily caps apply to the cloud voice. They count different things, and either one can run out
first:

- **Upload budget** (`voice.realtime_route.daily_upload_budget_s`, default 1800 s, so 30 minutes
  of audio per day). It counts the microphone audio sent, the added closing silence included. When
  it runs out, the robot keeps answering. It sends the local Vosk transcript as text instead of the
  audio. With `turns: server`, an utterance whose stream the budget cuts part way is not answered
  (its audio already left; the robot shows the did-not-get-it cue); the next one goes as text. The
  count is kept in `realtime_upload.json` in the data folder, so a restart does not reset it.
- **Token budget** (`llm_routes[].daily_token_budget` of the route, default 200000 tokens per day).
  It counts the tokens the server reports for each answer, or an estimate when the server reports
  none. The installer's `pollen` entry does not set it, so the default applies. When it runs out,
  the route is blocked with reason `budget` until the next day. With the profile there is no local
  voice, so the robot plays the fallback cue instead of answering.

The debug report's `roboemot.realtime_route` section shows the upload used
(`upload_s_today`) next to `upload_budget_s`.

### The key: `roboemot secrets set`

SPEC 8 (Secrets), SPEC 12.

A route's `llm_routes[].api_key` should be `${secret:<name>}`. The value lives in the robot's secret
store, `secrets.json` in the data folder (mode 0600). A route whose secret cannot be read is
unavailable. It is never called with an empty key.

There are three ways to store a key:

- On the robot, run `/venvs/apps_venv/bin/roboemot secrets set hf_token`. It reads the value from
  the prompt or stdin, never from an argument. `roboemot secrets list` shows names only.
  `roboemot secrets remove` deletes one.
- Run the installer with `--secret hf_token`. It asks without echo, and sends the key over SSH.
- Use the web UI **Routes** tab, **API keys** card, with the admin confirmation. The web UI has no
  TLS, so the key travels in clear on the local network. Prefer SSH.

### Who counts as addressed

SPEC 8, Stages (stages 2 and 3).

These settings decide which utterances the robot answers. With the cloud voice and audio input,
they also decide which audio leaves the robot. They apply to the local voice too.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `voice.wake_word_policy` | `unless_enrolled_in_view` | `always`, `never`, `unless_enrolled_in_view` | When the wake word is needed. With `unless_enrolled_in_view`, anyone speaking while an enrolled person is in view is addressed without it. A stranger alone must say it. |
| `voice.fastpath.addressed_window_s` | `15.0` | s, 1 to 600 | Follow-up window. After an addressed utterance that needed the wake word, the next one that starts within this time is addressed too. It needs no wake word. |
| `voice.fastpath.window_max_s` | `120.0` | s, 1 to 3600 | The follow-up window never reaches further than this from the wake word that opened it. |
| `voice.direction.enabled` | `true` | on/off | Voice-at-face check. An utterance addressed without the wake word must come from the direction of a visible face. When it is off, music and TV can be answered. |
| `voice.direction.tolerance_deg` | `25.0` | deg, 1 to 90 | How far a sound direction reading may be from a face and still match it. |
| `voice.direction.min_match_share` | `0.5` | 0 to 1 | Share of the readings that must match a face. |
| `voice.direction.degraded_rule` | `auto` | `auto`, `engaged`, `reject` | What to do with too few direction readings. `reject` needs the wake word. `engaged` passes when attention is on a visible person. `auto` picks one of the two by the reason. |
| `voice.facing.enabled` | `false` | on/off | Facing gate. On top of the voice-at-face check, the face the voice came from must look at the robot. It stops a person watching a screen near the robot from being answered. It needs `voice.direction.enabled`. |
| `voice.facing.max_yaw_deg` | `30.0` | deg, 1 to 90 | A face looks at the robot when its head turn is at most this. |
| `voice.facing.min_share` | `0.5` | 0 to 1 | Share of the samples in which the face must look at the robot. |
| `voice.facing.cpu_max_percent` | `90.0` | %, 1 to 100 | Above this CPU load for `voice.facing.cpu_hold_s`, the head turn is not trusted. The voice-at-face check then decides alone. |
| `voice.facing.cpu_hold_s` | `10.0` | s, 0 to 600 | How long the CPU must stay above `voice.facing.cpu_max_percent`. |

An utterance with the wake word always passes both checks.

### Feedback without a voice: non-verbal cues

SPEC 8, Non-verbal cues.

With `voice.backend: none` the robot has no local voice. When it cannot speak, it plays a short
gesture and sound instead:

- `listening`: the audio left, and the robot waits for the answer.
- `not_heard`: no transcript came back.
- `fallback`: the route cannot answer, and the network is up.
- `offline`: the network is down.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `voice.cues.enabled` | `true` | on/off | Shows the non-verbal cues. |
| `voice.cues.listening_onset_s` | `0.3` | s, 0 to 3 | Delay before the listening gesture. An answer that starts sooner shows none. |
| `voice.cues.listening_hold_max_s` | `10.0` | s, 1 to 60 | Longest the listening gesture is held without an answer. |
| `voice.cues.listening_sound` | `true` | on/off | Plays a short, quiet blip when the listening gesture shows. |
| `voice.cues.volume_db` | `-6.0` | dB, -40 to 0 | Level of the cue sounds. The circadian volume offset adds to it. |

### Privacy consequences

- `voice.realtime_route.input: text` sends the local transcript as text.
  `voice.realtime_route.input: audio` sends the speaker's voice, a child's included, and the server
  transcribes it. Audio needs `privacy.realtime_audio`.
- With `privacy.pseudonyms_to_cloud` on, a cloud realtime route is blocked (`pseudonyms`), because
  the server would hear real names. Turn one of the two off, or set the route's
  `llm_routes[].locality` correctly.
- With `voice.direction.enabled` off, or on a robot with no sound direction, a TV can be addressed
  and its audio sent.

## 2. Local voice

SPEC 8 (Stages; Voice, expressivity and mood).

### What it does

Everything stays on the robot. Silero finds speech, Vosk transcribes it, an LLM route writes the
answer and Piper speaks it. Piper runs in its own process from a separate virtualenv, because it is
GPL-3.0. The installer turns the voice on (`voice.enabled: true`), creates the Piper virtualenv and
fetches the voice models (`roboemot models fetch --voice`). `--no-voice` leaves the voice off.
`--no-piper` skips Piper.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `voice.enabled` | `false` | on/off | Runs the voice pipeline. The installer turns it on. Needs restart. |
| `voice.backend` | `piper` | `piper`, `openai_speech`, `kokoro`, `none` | Speech synthesis. `none` means no local speech: only the realtime route's voice speaks. Needs restart. |
| `voice.fallback_backend` | `piper` | `piper`, `kokoro`, `none` | Offline fallback voice. Needs restart. |
| `voice.voices` | `{it: it_IT-paola-medium, en: en_US-amy-medium}` | per language | Piper voice per language. Needs restart. |
| `voice.asr.models` | `{it: vosk-small-it, en: vosk-small-en}` | per language | Vosk model per language. Needs restart. |
| `voice.models_dir` | `""` | path | Folder of the voice models. Empty uses `voice-models/` in the data folder. Needs restart. |
| `voice.piper.python` | `""` | path | Interpreter of the Piper virtualenv. Empty uses `piper-venv/bin/python` in the data folder. A change needs the admin confirmation. Needs restart. |
| `conversation.language` | `it` | language code | Default conversation language. The web UI offers only languages with installed voice models. |
| `voice.wake_word` | `null` | name | The robot's name, for the prompt and wake detection. When unset, the robot uses the name the platform reports (on Reachy Mini, the name the owner gave it). A value here always wins. |
| `voice.default_name` | `""` | name | Set by the manifest (Reachy Mini: `Reachy`). It is never spoken. It only decides when the manifest's name aliases apply. |
| `voice.barge_in.enabled` | `true` | on/off | Speech while the robot talks stops it. When it is off, only the stop keyword is heard while the robot speaks. |
| `voice.barge_in.duck.confirm_ms` | `1500.0` | ms, 300 to 5000 | With `voice.realtime_route.turns: server`: speech over the robot lowers its voice to `duck.gain` (0.25) and streams to the server. The robot stops when the server's speech detection confirms it. With no confirmation within this time the voice comes back and the stream ends (a false barge-in, counted in the debug report's `bargein.barge_ins`). If the stream may not go (an opt-in, the budget, a server gate, asleep, a realtime turn in flight, no session), the robot stops at once, as with `turns: robot`. Until the server confirms, the stream carries what the microphone hears, the robot's lowered voice included, so this bounds that audio: a change needs the admin. |

### Language

The language of an utterance is the speaker's registry preference (`preferences.language`) when a
Vosk model exists for it. Otherwise it is `conversation.language`. Otherwise it is the first
language in `voice.asr.models`.

### Wake word and the platform name

The small Vosk models cannot spell a made-up name such as "Reachy". So the robot wakes on phrases
of common words in the final text, per language (`voice.keywords.<language>.wake_phrases`):

- Italian: `ehi robot`, `ciao robot`
- English: `hey robot`, `hello robot`

When the robot has a name (`voice.wake_word`, or the platform's name), each language adds its
`voice.keywords.<language>.name_wake_templates`: `ciao {name}`, `ehi {name}` and `hey {name}` in
Italian, `hey {name}` and `hello {name}` in English. This happens only when every word of the name
is in that recognizer's vocabulary (the shipped small Italian model has `hey`; with a model that lacks
it, only the server's transcript matches it). The Reachy Mini manifest adds the spellings Vosk produces for
"Reachy" as name aliases: `reati` in Italian, `riyadh she` in English. The bare name wakes the
robot when it opens the final text, or anywhere in a short final text, at most
`voice.fastpath.alias_wake_max_words` words (default 4).

The robot also answers to `voice.extra_names` (default `robot`) exactly as to its own name, in
every language: "robot", "senti robot, ...", "hey robot". Set it to `[]` to keep the name alone.
A side effect: a short sentence that mentions a robot ("il robot è rotto") wakes it. While
the robot's own radio plays, "robot" alone does not wake it (a song can say it): say its name
or a wake phrase such as "ehi robot".

Changing the name from the web UI needs the admin confirmation. The robot cleans the name before
it goes into the prompt.

**Privacy.** Nothing leaves the robot, unless an LLM route is a cloud route (next section).

## 3. LLM routes

SPEC 8 (LLM router, OpenAI-compatible routes, Secrets).

### What it does

`llm_routes` is an ordered list of OpenAI-compatible endpoints. The router tries them in order. It
moves to the next one after a timeout or an error. A `kind: realtime` route is only for the cloud
voice; chat requests never use it. When no route answers, the robot says
`conversation.fallback_lines`. With no local voice, it plays the fallback cue instead.

By default the list is empty. Add routes in `app.yaml` or on the web UI **Routes** tab.

The **Add a route** card offers presets under **Start from a preset**: Gemini Live, and the robot
platform's own realtime route when its settings plugin has one (Reachy Mini: Pollen's server). A
preset fills in the form and picks its key when the key is stored. When the key is missing, the card
names it and fills the name into the **API keys** card. A preset is hidden while a route of its name
exists, so a route written by the installer or `app.yaml` stays the one in use. The presets live
in `roboemot/webui/route_presets.yaml`.

```yaml
llm_routes:
  - name: cloud
    base_url: https://api.example.com/v1
    api_key: ${secret:cloud_key}
    model: some-model
    locality: cloud
```

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `llm_routes[].name` | `""` | letters, digits, `_`, `-`; at most 64 | Route name. Required. |
| `llm_routes[].base_url` | `""` | http(s) URL | OpenAI-compatible base URL. Required. |
| `llm_routes[].api_key` | `none` | text or `${secret:name}` | The key. Use `${secret:name}`. A literal key sits in `app.yaml` in clear. The default is the literal text `none`. |
| `llm_routes[].model` | `""` | model id | Model id. Required. |
| `llm_routes[].kind` | `chat` | `chat`, `realtime` | `chat` is a Chat Completions route. `realtime` is the realtime speech route. A change on a route with a key needs the admin confirmation. |
| `llm_routes[].locality` | `auto` | `auto`, `local`, `cloud` | Whether the route may see real names. `auto` treats loopback, private addresses, `*.local` and names without a dot as local. Everything else is cloud. A local proxy that forwards to a cloud provider must be set to `cloud`. |
| `llm_routes[].first_token_timeout_s` | `3.0` | s, 0.1 to 30 | Moves to the next route when the first token takes longer. |
| `llm_routes[].stall_timeout_s` | `5.0` | s, 0.1 to 60 | Longest gap between chunks once the answer has started. |
| `llm_routes[].max_tokens` | `300` | tokens, 16 to 8192 | Reply token cap. |
| `llm_routes[].daily_token_budget` | `200000` | tokens per day, at least 0 | Daily token cap. Past it, the route is skipped until the next day. |
| `llm_routes[].context_budget_tokens` | `8192` | tokens, 256 to 2000000 | Prompt budget per request, at 4 characters per token. The oldest turns are dropped to fit. |
| `llm_routes[].connect_timeout_s` | `null` | s, 1 to 30 | A realtime route's own `voice.realtime_route.connect_timeout_s`. `null` uses the shared value. The route form's **Connect timeout (s)** field sets it. |
| `conversation.turn_reserve_tokens` | `256` | tokens, 16 to 8192 | Room every route's context budget must leave beyond the system prompt, for the newest turn. It is checked when the configuration loads. |

### Secrets and locality guardrails

- A route with a `${secret:name}` key is pinned to its approved `llm_routes[].base_url` and
  `llm_routes[].api_key`. Changing either, or `llm_routes[].kind`, needs the admin confirmation. A
  new endpoint host needs one more confirmation in the web UI, because the key will be sent there.
- Making a route local needs the admin confirmation, because a local route sees real names. This
  covers `llm_routes[].locality`, `llm_routes[].base_url` and a new route.

### How to check a route

- On the robot, run `roboemot llm check <route>` for a chat route and `roboemot realtime check
  <route>` for a realtime route.
- Or use the web UI **Routes** tab, **Check**. Prefer it: the CLI does not see values saved in the
  web UI.

**Privacy.** A cloud route receives the conversation text, the speaker summary and the scene
summary. With `privacy.pseudonyms_to_cloud` on, it receives aliases instead of registry names.

## 4. Safety

SPEC 11A (Guardrails), SPEC 12 (Physical safety).

### What it does

The safety settings cap how the robot moves and what happens when commands stop. Two rules apply:

- **At runtime, safety only gets more conservative.** The web UI and the API may tighten a
  `safety.*` value. Loosening one needs the admin confirmation and is written to `app.yaml`, not to
  the web UI file. The same rule covers every field with a safe direction outside `safety.*`, for
  example `privacy.pseudonyms_to_cloud` and `voice.echo_tail_ms`.
- **Manifest limits are ceilings.** No layer can exceed the joint limits and dynamics in the robot
  manifest (`pose_groups`, `dynamics`, `constraints`). A manifest without limits is rejected.

| Key | Default | Unit, range | Safe direction | What it does |
| --- | --- | --- | --- | --- |
| `safety.watchdog_ms` | `200.0` | ms, 20 to 2000 | lower | The robot returns home slowly when no command arrives for this long. |
| `safety.watchdog_return_factor` | `0.3` | 0.01 to 1 | lower | Speed factor of the watchdog's return home. |
| `safety.soft_stop` | `hold_position` | `hold_position` | none | Soft stop behaviour. |
| `safety.hard_stop` | `disable_motors` | `disable_motors` | none | Hard stop behaviour. |
| `safety.constraint_margin_deg` | `3.0` | deg, 0 to 20 | higher | Coupled constraints (head and body yaw) are planned this far inside their limit. |
| `safety.allow_unmeasured_dynamics` | `false` | on/off | off | Runs with manifest dynamics still `null`. It is for development only. The installer's `--dev` turns it on. |
| `safety.unmeasured_dynamics_fallback_vel` | `0.5` | rad/s, 0.01 to 10 | lower | Velocity cap for unmeasured dynamics (development only). |
| `safety.unmeasured_dynamics_fallback_acc` | `2.0` | rad/s^2, 0.01 to 100 | lower | Acceleration cap for unmeasured dynamics (development only). |
| `safety.unmeasured_dynamics_fallback_lin_vel` | `0.02` | m/s, 0.001 to 1 | lower | Linear velocity cap for unmeasured translations (development only). |
| `safety.unmeasured_dynamics_fallback_lin_acc` | `0.1` | m/s^2, 0.001 to 10 | lower | Linear acceleration cap for unmeasured translations (development only). |
| `safety.extra_prompt_rules` | `[]` | list of text | none | Rules added to the system prompt's safety block. A change needs the admin confirmation. |

The Reachy Mini manifest's dynamics are `null`: they are to be measured in milestone M0
(SPEC 4A, Reachy Mini manifest). While they are `null`, the robot runs only with
`safety.allow_unmeasured_dynamics: true` (the installer's `--dev`), and the limiter uses the
fallback caps above.

The stop keyword, the soft stop and the hard stop work in every state, asleep or awake.

**A pose the robot cannot reach** (SPEC 12A, External control). When the robot's measured pose
stops following the commands, the motion loop lets go for a while (a hand on the head, the
platform's own go-to-sleep) and takes control back once the pose has been still for
`motion.platform_move_grace_s`. If it then drives the same joint toward the same target and
stops at the same place again, something blocks it (the head meets the body). The loop then
holds where the joint stopped and does not try again until that joint's target changes (a wake,
a face to look at, another rest pose). The debug report counts it in `roboemot.motion`
`unreachable`, with the joint, the target and where the joint stopped in `unreachable_last`. The
Live tab shows the motion state "Fermo: obiettivo irraggiungibile" while the loop holds.

A smaller press, less than the divergence tolerance short of its target, is **not** stopped. The
loop only counts it: when the written command and the pose have both been still for
`steady_offset_s` while further apart than `steady_offset_rad`, `steady_offsets` goes up and
`steady_offset_last` names the joint, both values and how long it lasted. The report also shows,
per joint, the measured value (`measured`), the last value the loop wrote (`commanded`) and the
target (`target`).

| Key | Default | Unit, range | Safe direction | What it does |
| --- | --- | --- | --- | --- |
| `motion.external.repeat_margin_s` | `3.6` | s, 0.5 to 60 | higher | A second stop at the same place within the detection times (`lag_window_s + max_state_age_s + confirm_s`) plus this margin after taking control back is a repeat. |
| `motion.external.same_target_rad` | `0.05` | rad, 0.005 to 0.5 | higher | Two stops closer than this are the same place; a held joint resumes when its target moves further than this, or off the stop. |
| `motion.external.same_target_m` | `0.005` | m, 0.0005 to 0.05 | higher | The same for translations. |
| `motion.external.unreachable_repeats` | `1` | 1 to 10 | lower | Repeats before the loop holds. |
| `motion.external.hold_back_off_rad` | `0.01` | rad, 0.001 to 0.05 | lower | The hold pose backs a held joint off its stop by this, away from the target. |
| `motion.external.hold_back_off_m` | `0.001` | m, 0.0001 to 0.005 | lower | The same for translations. |
| `motion.external.sticky_expiry_s` | `180.0` | s, 10 to 3600 | higher | A second hold at the same stop takes only a target off the stop for this long, then any target change. |
| `motion.external.steady_offset_rad` | `0.04` | rad, 0.005 to 1 | none | Report only: a still joint this far from a still command is counted in `steady_offsets`. |
| `motion.external.steady_offset_m` | `0.005` | m, 0.0005 to 0.1 | none | The same for translations. |
| `motion.external.steady_offset_s` | `3.0` | s, 0.2 to 60 | none | How long that offset must last to be counted. |
| `motion.external.tolerance_rad` | `0.15` | rad, 0.01 to 1 | lower | Divergence from the commands that counts as external control; raising it loosens safety. |
| `motion.external.tolerance_m` | `0.02` | m, 0.002 to 0.1 | lower | The same for translations. |

**A joint that is not responding** (SPEC 12A). When a joint stays still while its targets keep
moving, every web UI page shows a banner that names it. It is a warning only. It clears once the
joint follows changed targets again. The names come from the manifest's `joint_names`.

| Key | Default | Unit, range | Safe direction | What it does |
| --- | --- | --- | --- | --- |
| `motion.joint_fault.attempts` | `3` | attempts, 2 to 20 | none | Targets in a row the joint must ignore before it is reported. |
| `motion.joint_fault.min_s` | `20.0` | s, 1 to 600 | none | The ignored targets must spread over at least this long. |
| `motion.joint_fault.still_rad` | `0.03` | rad, 0.005 to 0.1 | none | A joint that moves further than this is not stuck. |
| `motion.joint_fault.still_m` | `0.004` | m, 0.0005 to 0.02 | none | The same for translations. |
| `motion.joint_fault.follow_rad` | `0.1` | rad, 0.03 to 0.5 | none | How far a reported joint must move toward a changed target to count as following it. |
| `motion.joint_fault.follow_m` | `0.01` | m, 0.004 to 0.05 | none | The same for translations. |
| `motion.joint_fault.follow_moves` | `2` | moves, 1 to 20 | none | Changed targets it must follow before the warning clears. |

## 5. Circadian rhythm, quiet hours and presence

SPEC 7A.

### What it does

The robot simulates a day. It is `awake`, `drowsy` or `resting`. Sleep pressure builds while it is
awake. An internal clock, set by the camera's light level, decides when it is most alert. Resting
is a RoboEmot behaviour with the motors on: smaller motion, a quieter voice, slower vision. The
robot still answers in every state, only more quietly.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `circadian.enabled` | `true` | on/off | Runs the circadian rhythm. Turning it off also turns off quiet hours. |
| `circadian.quiet_hours` | `["22:30", "07:00"]` | local time, start and end | Window in which resting is forced, unless people present keep the robot awake. |
| `circadian.presence_keeps_awake` | `true` | on/off | People present and active prevent resting, inside quiet hours too. |
| `circadian.presence_window_s` | `60.0` | s, 1 to 3600 | People seen, recognised or attended to within this time count as present. |
| `circadian.wake_hold_s` | `300.0` | s, 10 to 3600 | How long the wake word keeps a resting robot awake. |
| `circadian.nap_after_s` | `1800.0` | s, 300 to 86400, or `null` | Day nap: with no face in view and no speech addressed to the robot for this long, outside quiet hours, the robot rests (reason `nap`) until a face or addressed speech wakes it for `wake_hold_s`. A television does not count. Only time outside quiet hours adds up. `null` turns naps off. |
| `circadian.nap_resume_after_s` | `180.0` | s, 60 to 3600, below `nap_after_s` | After a nap that a light, motion or a loud sound ended, with no face, addressed speech or conversation since, the robot naps again after this much idle time (counted from the end of `wake_hold_s`) instead of `nap_after_s`. Quiet hours and turning naps off cancel a pending resume. |
| `circadian.peak_hour` | `15.0` | h, 0 to 24 | Hour of the day at which alertness peaks. |
| `circadian.drowsy_threshold` | `0.55` | 0 to 1 | Sleepiness above which the robot is drowsy. |
| `circadian.resting_threshold` | `0.75` | 0 to 1 | Sleepiness above which the robot rests. |
| `circadian.light_source` | `camera` | `camera`, `clock_only` | What sets the internal clock. `clock_only` uses the clock, and `circadian.location` if set. |
| `circadian.location` | `null` | `{lat, lon}` | Optional location for clock-only mode. It is private: the web UI masks it. |

Quiet hours also stop the robot's look-around scans.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `world.scan.alone_after_s` | `120.0` | s, 10 to 3600 | With no face in view and no sound for this long, the robot is alone and holds still: no look-around scans or glances. Breathing and reflexes go on. A face or a sound ends it at once. Never shorter than `circadian.presence_periods` face-detection periods, so a robot whose vision runs slowly is not fooled by a still face. With reflexes off, a loud sound does not count, only speech the listener hears. |

The Live tab says why the robot rests (a nap, quiet hours, sleepiness, an app hold) and when it is
alone.

**Not the same as the robot's sleep.** The owner can put the robot to sleep from the platform
(motors off). With the default `runtime.pause_when_asleep: true`, RoboEmot then pauses perception,
the listener and the behaviour tick, stops the microphone capture (nothing can use the sound
then), and nothing is sent to the cloud while the robot sleeps. A wake word does not wake a robot
the platform put to sleep.

**Privacy.** With `circadian.light_source: camera`, the robot reads only a light level from the
frames. No frame is stored.

## 6. Privacy switches

SPEC 12 (Data).

Every privacy option is off by default. Turning one on is an opt-in and needs the admin
confirmation. The web UI masks `privacy.*` values in its list. It shows them only on request, with
the PIN.

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `privacy.realtime_audio` | `false` | on/off | Opt-in. Lets addressed microphone audio leave the robot for the realtime route. The installer's `--cloud-voice` turns it on. |
| `privacy.realtime_audio_unaddressed` | `false` | on/off | Opt-in. With `voice.realtime_route.turns: server`, lets every speech segment the robot hears while awake stream to the realtime route, not only speech meant for the robot; `server_gates` can narrow it. Without it `turns: server` runs as `robot`. The installer's `--cloud-voice` turns it on. |
| `privacy.realtime_platform_id` | `false` | on/off | Opt-in. Lets the platform's session provider send the robot's stable platform identifier with each session request (platform mode only). The server can then link all sessions of this robot. |
| `privacy.pseudonyms_to_cloud` | `false` | on/off | Sends pseudonyms instead of registry names to cloud routes, and puts the names back in the answer. A remote speech voice still hears the names it speaks. It blocks a cloud realtime route. Its safe direction is on: turning it off again needs the admin confirmation. |
| `webui.live.enabled` | `false` | on/off | Opt-in. Serves the Live tab: mood, who is in view by name, conversation phase. |
| `webui.live.transcript` | `false` | on/off | Opt-in. Keeps the recent conversation, as text, in memory for the Live tab. It is never saved, logged or reported. |
| `webui.live.video` | `false` | on/off | Opt-in. Serves a live camera preview to the Live tab. It needs `webui.live.enabled`. Every open page shows a banner while someone watches. |

These rules hold whatever the switches say:

- Frames, audio and face embeddings are never written to logs.
- API keys are never logged, shown or returned. A route whose `${secret:name}` cannot be read is
  not called.
- The debug report holds codes and numbers, never text, audio or names.

## 7. Following a shown object

SPEC 5 (Detect-then-track of the shown object), SPEC 13.

### What it does

When you show the robot a thing (a cup in your hand), it looks at the thing and follows it. The
object detector (NanoDet) runs only about 3 times a second during such a look, and it can miss a
frame. Between two detector runs a small tracker (VitTrack) follows the shown thing, so the gaze
stays on it while it moves. The detector still decides what the thing is: each detector run
confirms the tracker or starts it again. The tracker follows only the one shown thing, and only
during a look.

The tracker needs its model file. `roboemot models fetch --all` (and the installer) downloads it.
Without the file, or with an OpenCV older than 4.9, the robot runs as before, and the debug report
says why (`roboemot.vision.object_track`, `state: unavailable` with the `reason`).

| Key | Default | Unit, range | What it does |
| --- | --- | --- | --- |
| `vision.object_track.enabled` | `true` | on/off | Runs the tracker during a look at a shown thing, when its model file is there. |
| `vision.rates.object_track_hz` | `5.0` | Hz, 0.5 to 30 | How often the tracker runs between detector runs. The robot's state (resting, speaking) lowers it like every vision rate. A run takes about 50 ms on a Raspberry Pi 4 (the opencv_zoo benchmark; not measured on the robot yet). |
| `vision.object_track.score_min` | `0.3` | 0 to 1 | Below this tracker score the thing counts as lost, and the tracker stops. |
| `vision.object_track.confirm_max_s` | `3.0` | s, 0.2 to 30 | The tracker stops when the detector has not seen the thing for this long. |
| `vision.object_track.reseed_iou` | `0.5` | 0 to 1 | When the detector's box and the tracker's box overlap less than this, the tracker starts again on the detector's box. |
| `vision.object_track.box_area_ratio_max` | `4.0` | 1.1 to 100 | A tracker box this many times larger (or smaller) than the detector's box is a drift: the tracker stops. So does a box whose centre leaves the picture. |

**Privacy.** The tracker keeps a small picture of the thing in memory while it follows it. It is
never stored or logged.

## Troubleshooting

SPEC 8 (Realtime speech route), SPEC 12A (Diagnostics).

The Live tab's **What's happening** panel (**Cosa succede**) shows a status line, the conditions
that hold now (notes), and the last decisions with their reasons. It needs `webui.live.enabled` and
`webui.live.activity` (on by default). The labels follow the UI language. The tables quote them in
English and Italian where both are given; decisions are quoted in English.

The status line shows one status: the first that holds, in this order (`_status` in
`packages/roboemot-core/src/roboemot/runtime/live.py`):

| Order | Status line (English / Italian) |
| --- | --- |
| 1 | "Motors off" / "Motori spenti" |
| 2 | "Answering" / "Sta rispondendo" |
| 3 | "Cut off by a barge-in" / "Interrotto da chi parlava" |
| 4 | "Waiting for the answer" / "Aspetta la risposta" |
| 5 | "Sending what you said to the cloud" / "Sta mandando al cloud quello che hai detto" |
| 6 | "Listening" / "In ascolto" |
| 7 | "Offline: the network is down" / "Offline: la rete non c'è" |
| 8 | "Cloud voice down" / "Voce cloud non disponibile" |
| 9 | "Napping: nobody seen or heard for a while" / "Fa un pisolino: nessuno visto o sentito da un po'" |
| 10 | "Resting (circadian rhythm)" / "Riposa (ritmo circadiano)" |
| 11 | "Alone: nobody seen or heard, holding still" / "Da solo: nessuno visto o sentito, sta fermo" |
| 12 | "Idle" / "In attesa" |

So "Offline" hides "Cloud voice down", and so does a conversation in progress. The reason code is
not in the status line. It is in a separate note: "The cloud voice is down ({reason})." /
"La voce cloud non è disponibile ({reason})." The network note is "The network is down." /
"La rete non c'è."

### Cloud voice reason codes

The note "The cloud voice is down ({reason})." / "La voce cloud non è disponibile ({reason})." shows
one of these codes:

| Reason | What it means | What to check |
| --- | --- | --- |
| `connection_lost` | The socket to the server dropped. | Usually nothing. The route reconnects in the background, with backoff. If it keeps coming back, check the robot's internet access. |
| `connect_failed`, `connect_timeout` | The robot could not open a session within `voice.realtime_route.connect_timeout_s`. | Internet access and the server's status. The route keeps retrying. |
| `closed_by_server` | The server closed the session. | The route reconnects in the background. If it repeats, run the route's **Check** on the Routes tab. A `provider_http_401` or `provider_http_403` there means the token is wrong or expired. Store a new one with `roboemot secrets set`. |
| `no_opt_in` | `voice.realtime_route.input: audio` without `privacy.realtime_audio`. | Turn the opt-in on (admin confirmation), or set `voice.realtime_route.input: text`. |
| `pseudonyms` | `privacy.pseudonyms_to_cloud` is on and the route is a cloud route. | Turn one of the two off. |
| `budget` | The route's `llm_routes[].daily_token_budget` is used up for the day. | Wait for the next day, or raise the budget. |
| `unavailable` | The router has no usable route of that name. The causes: the route's `${secret:name}` cannot be read (the router marks the route unavailable), the route's link is offline by the reachability checks, or the router is missing. | `roboemot secrets list` for the key's name; the network; the debug report. |
| `no_route` | `voice.realtime_route.route` names no `llm_routes` entry. | The route name, and a web UI value saved for it. |
| `no_extra`, `provider` | The `realtime` extra (websockets) or the robot's session provider is missing. | Run the installer again. |

### Symptoms

| Symptom | Live tab shows | What to check |
| --- | --- | --- |
| The robot does not answer, and the network is down. | "Offline: the network is down" / "Offline: la rete non c'è" | The robot's Wi-Fi. When spoken to, the robot plays the offline cue or says the offline phrase. |
| It does not answer without the wake word. | "Not answered: the voice did not come from a face", "Not answered: not facing the robot (head turned … deg, limit … deg)", "Not answered: no facing data (no head turn measured)" or "Not answered: the cloud model skipped it (conversation: …)" | The profile sets `voice.wake_word_policy: never`, so the voice-at-face check and the facing gate decide. Face the robot and look at it, or say the wake phrase. Outside a conversation (`voice.realtime_route.conversation_span_s`), the server answers only words clearly meant for the robot. With policy `always` or `unless_enrolled_in_view`, the decision is "Not answered: no wake word". |
| It answers the TV. | "Answered (…)" | Check that `voice.direction.enabled` and `voice.facing.enabled` are on, and turn on `voice.realtime_route.skip_tool`. Known limits (SPEC 8, Stages): a face on the screen that looks into the camera passes, and a sound from behind the robot can be mirrored onto a face in front. Its audio still reaches the server. |
| No sound at all when the cloud voice fails. | "Fallback sound: the cloud voice could not answer and there is no local voice" | With `voice.backend: none`, the cues are the only feedback. If `voice.cues.enabled` is off, the robot stays silent. Turn it on. Cues are also muted while the robot sleeps. |
| The cloud does not return what you said. | "No transcript from the cloud within … s" | The server's delay. Raise `voice.realtime_route.transcript_timeout_s` (at most 15 s). |
| The robot is still. | "Motors off" / "Motori spenti" | The platform holds the motors off. Wake the robot from the platform's app. |

When the web UI and `app.yaml` disagree, the web UI wins. Look at the field's source layer on the
Settings tab, and reset it there.
