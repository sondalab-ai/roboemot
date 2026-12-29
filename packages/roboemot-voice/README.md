# roboemot-extra

Local building blocks for expressive, emotional interaction. Each part runs as its own service.

| Part | Status |
|---|---|
| **Voice** (`voice_service/`) | Ready, described below |
| **Visual** | Planned |

## Voice service

Send speech, get a spoken reply in the same language, with an emotion that fits. Speech processing runs locally. Your model and tool settings determine what leaves the computer.

    audio -> Kitten-ASR -> language model -> Higgs TTS 3 -> audio
             words,        what to say,      the reply, spoken
             language,     in which tone     with that tone
             emotion

Other systems only send audio and get audio back. The emotion, the wording and the language are decided
in between.

**Higgs TTS 3, which does the speaking, is for personal use and evaluation.** A commercial product or service needs a
licence from its maker, and so does offering it to others as an API. See [Licences](#licences).

### Contents

- [Quick start](#quick-start)
- [Dashboard](#dashboard)
- [Move it into a project](#move-it-into-a-project)
- [API](#api)
- [Tools and skills](#tools-and-skills)
  - [Optional tool worker](#optional-tool-worker)
  - [Search the web](#search-the-web)
  - [Documents and MCP](#configure-documents-and-mcp)
- [Settings](#settings)
- [The language model](#the-language-model)
- [How it works](#how-it-works)
- [Working with emotions](#working-with-emotions)
- [Speed and GPU memory](#speed-and-gpu-memory)
- [Security and privacy](#security-and-privacy)
- [Limits](#limits)
- [Troubleshooting](#troubleshooting)
- [Licences](#licences)

## Quick start

One script installs, sets up and starts everything, on Windows, macOS and Linux. It needs Python 3.9 or newer and a
language model with an OpenAI-compatible API. These steps use Unsloth Studio.

| System | Speech runs on |
|---|---|
| Windows or Linux with an NVIDIA GPU (12 GB recommended) | The GPU |
| Mac with Apple Silicon, macOS 14 or newer | The GPU for speaking, the CPU for listening |
| Windows or Linux without an NVIDIA GPU | Not supported by Higgs. `TTS_ENGINE=kitten` runs on the CPU, slowly and with less emotion |

Intel Macs do not work, because PyTorch no longer supports them. The service has only been run on Windows so far, see
[Limits](#limits).

1. In Unsloth Studio, download `unsloth/gemma-4-26B-A4B-it-qat-GGUF` (`UD-Q4_K_XL`) and create an API key.

2. Start the script in this folder. On macOS and Linux, type `python3` instead of `python`.

       python roboemot.py

   It asks before installing, then for the host, the port, HTTPS when other devices can reach it, an API key, the language model and how it shares the GPU with speech. Enter takes the suggested
   answer. Keys stay hidden while you type and are never saved. The first start also downloads the speech models.

3. Open the address it shows to give the voice a character, try it and see its status. Ctrl-C stops the service.

To call it from another program, send a recording:

    curl --data-binary "@question.wav" http://127.0.0.1:8100/v1/converse -o reply.wav

| Command | |
|---|---|
| `roboemot.py` | Asks what it needs, then starts the service. Also installs whatever is missing or outdated |
| `roboemot.py setup` | Only installs or updates the packages |
| `roboemot.py check` | Shows what is ready. Changes nothing |
| `roboemot.py clean` | Deletes the installed packages and speech models, after asking |
| `roboemot.py --help` | Lists all flags |

**Without questions**, for example at startup or from another script: flags and environment variables answer them, and
`--yes` takes the default for the rest. A network address always needs `VOICE_API_KEY`.

    VOICE_API_KEY=... LLM_API_KEY=... python3 roboemot.py --yes --host 0.0.0.0 --port 8100

## Dashboard

The service has its own dashboard at `/dashboard/`. There is nothing extra to install or start.

| Section | |
|---|---|
| **Persona** | Name, description, reply length, whether it may give long answers when asked. Also shows the exact instructions the language model gets |
| **Attitude** | Warmth, energy, humour, directness, formality, how it reacts to emotion, which tones and sounds it may use, whether it stresses single words, whether it thinks about the person's feeling first, and whether it starts as soon as possible |
| **Voices** | A female or a male voice, with a preview of five tones, generated or human samples, delivery, how strongly the tone shapes the voice, and how often a passage may be spoken again |
| **Test** | **Talk** and **Type** answer with the whole saved character. **Voice only** says your exact text or one of ten ready sentences, one per tone, with either voice. Persona and attitude play no part there. Language applies to the whole page, and the sentences follow it. **Hands-free** in Talk listens all the time, answers when you stop talking and can be interrupted. Speech plays as it is made. Talk and Type also show what the model wrote and what the voice got. Shows the tone of every passage, the voice used and the time per step |
| **Activity** | A diagram of the service that lights up live: your program, hearing, layer 1 (the voice), speaking, layer 2 (the facts), the built-in tools and your program's tools. A number on each part says how many requests are there, and a line flashes as a request moves on. Below it, the requests running now and their latest steps: tones, tool names and timings, never what was said. It only watches while it is open |
| **Status** | Whether each part works, GPU memory, typical speed and the last 50 requests. **Run full check** tries speaking, listening and thinking once |

- **Saving applies to every caller, from the next request on.** No restart is needed. A conversation that is already
  going keeps its earlier turns, so its old character can linger. Start a new one for a clean comparison.
- The character is stored in `profile.json`, in the folder the service is started from. Copy that file to reuse the
  character elsewhere.
- Once saved, it wins over `PERSONA`, `VOICES_JSON` and `MAX_TAKES`. **Restore defaults** deletes the file, and those
  variables count again.
- With `VOICE_API_KEY` set, the dashboard asks for the key and keeps it only in that browser tab.
- Browsers allow the microphone only on this PC's own address or over HTTPS. To talk to it from another device, start it with
  `--https` (see [HTTPS](#https)). Otherwise use a recording there.

The look comes from [`@sondalab/ui-kit`](https://github.com/sondalab-ai/sondalab-ui). The files it needs are included in
`voice_service/dashboard/kit`, so there is no build step and nothing is loaded from the internet.

## Move it into a project

The folder can go anywhere on this computer and be renamed: the script finds its own files. Stop the service first.

Packages and models are in `.runtime`, about 12 GB. It moves along with the folder and Git ignores it. On another computer,
leave it out and run `roboemot.py` there. To keep it somewhere else, set `VOICE_HOME`.

| File | Needed for |
|---|---|
| `voice_service/` | The service itself |
| `pyproject.toml` | Its dependencies |
| `integration/` | Nothing here. It is for the systems that call the service |
| `roboemot.py`, `launcher/` | Installing, setting up and starting it. Leave them out if you do that yourself |

**Run it as its own process and call it over HTTP.** It pins exact versions of large packages, holds several GB
of GPU memory and loads models at startup, so it mixes badly with another application's environment.
Any language that can send an HTTP request can use it.

**To connect another system**, start with the [`integration`](integration) folder: an exact [spec](integration/SPEC.md), including sound in both
directions, [prompts](integration/PROMPTS.md) for coding agents, and clients to copy for Python and web pages.

To manage the environment yourself, install the PyTorch build for your GPU first, then the package:

    uv pip install torch torchaudio --torch-backend=auto
    uv pip install ./roboemot-extra
    voice-service

`create_app()` in `voice_service/app.py` returns a FastAPI app for use with your own ASGI server. Use one worker
process, because each one loads its own models. Do not mount it inside another FastAPI app: mounted apps do not
run their startup code, so the models would never load.

| Module | Role |
|---|---|
| `config.py` | Settings from environment variables |
| `voices/` | The samples the two voices imitate, and in `human/` those of real people |
| `audio.py` | Decodes incoming audio safely, encodes the WAV reply |
| `speech.py` | Kitten-ASR, and the check on the spoken reply |
| `higgs.py` | Higgs TTS 3: downloads, starts and talks to its engine |
| `kitten.py` | Kitten-TTS 2, not used unless `TTS_ENGINE=kitten` |
| `gpu.py` | GPU memory in use |
| `brain.py` | Prompt, emotions, and parsing of the language model's answer |
| `memory.py` | Conversation memory |
| `profile.py` | The character: checks, saves and loads it |
| `health.py` | Timings, errors and health checks |
| `dashboard/` | The dashboard: plain HTML, CSS and JavaScript |
| `live.py` | Live conversations: finds turns, plays replies at their own speed, handles interruptions |
| `app.py` | HTTP API, queue and errors |

## API

For a conversation that people can interrupt, use the WebSocket `/v1/live`: send the microphone, play what comes back, and the
service does the rest. A robot can also send its own character (persona, body and safety rules) in the `hello`, and what is around it
as a `situation`. See the [spec](integration/SPEC.md#3-a-live-conversation-ws-v1live). Everything below is for single requests.

### `POST /v1/converse`

Send the audio as the raw body, or as the form field `file`. Accepts WAV, MP3, FLAC, OGG/Opus, WebM, M4A and AAC.
Returns a WAV file.

| Option | |
|---|---|
| `?format=stream` | Sends every passage as soon as it is spoken. See [Streaming](#streaming) |
| `?format=json` | Returns the transcript, emotions, reply text and base64 audio instead |
| `?language=Italian` | Skips language detection. Useful for very short clips |
| `?debug=true` | Also returns what the language model wrote and what the voice got, with `json` and `stream`. See [Debugging](#debugging-replies) |
| `X-Session-Id: <id>` | Remembers the conversation. One id per conversation: 1-128 letters, digits or `. _ : @ + -` |
| `X-Heard: <number>` | How many passages of the previous reply were heard, when it was interrupted. See [Interrupting](#interrupting) |
| `Authorization: Bearer <key>` | Required when `VOICE_API_KEY` is set |

WAV replies carry the headers `X-Language`, `X-Emotion`, `X-Request-Id` and `Server-Timing` (milliseconds per step).

The JSON reply:

    {
      "request_id": "...",
      "language": "Italian",
      "input": {"text": "...", "emotions": ["sad"], "delivery": [], "sounds": []},
      "reply": {"text": "...", "markup": "[tender] ...", "emotion": "tender", "sound": null, "takes": 1, "word_match": 1.0},
      "passages": [{"text": "...", "markup": "[tender] ...", "emotion": "tender", "sound": null, "takes": 1, "word_match": 1.0}],
      "seconds": {"decode": 0.0, "wait": 0.0, "listen": 0.0, "think": 0.0, "speak": 0.0},
      "audio_wav_base64": "..."
    }

A long answer has several `passages`, each with its own tone. `reply` sums them up: all the text, the first tone, the most
takes and the lowest match. `markup` is the text with its tone and sound. `takes` is how many times the reply was spoken before it was accepted. `word_match` is the share of words heard back
correctly, from 0 to 1. It is `null` for speech that was sent without listening to it first, see [Streaming](#streaming).

### Interrupting

With `/v1/live` this happens by itself. With single requests, a reply is sent faster than it plays, so when someone interrupts, the service may have said more than they heard. To keep the
conversation right:

1. Stop playing and close the connection. The service stops working on that reply.
2. Send the new speech with `X-Heard`, the number of passages that were played. The rest is forgotten, and the model knows
   that it was cut off.

With `X-Heard: 0` the person was not done talking, so the previous question and the new one are answered together as one. The
header is safe to send every time, and belongs with an `X-Session-Id`. In the dashboard, `ear.js` and `turn()` in `dashboard.js` show
a complete hands-free client, which ignores a "mhm" with the help of `/v1/listen`.

### Debugging replies

With `?debug=true`, `converse` and `reply` show where a tone, a sound or a stressed word got lost:

- `debug.llm` is the language model's own text, before anything is removed. In a stream it is a line of its own before `end`
  or `error`: `{"type": "debug", "llm": "..."}`.
- A tone that is not on the list becomes the closest one that is (`furious` becomes `angry`), or else `mundane`.
- `sent`, in every passage, is the text the voice engine got, with its own tags. Tones such as joyful, tender and sad have no
  tag with Higgs: there the sample sets the mood.

The Test page shows both under every reply in **Talk** and **Type**. Neither is logged.

### Streaming

With `?format=stream`, `converse`, `reply` and `say` answer with one JSON object per line (`application/x-ndjson`):

    {"type": "start", "request_id": "...", "language": "Italian", "input": {"text": "...", ...}}
    {"type": "filler", "audio_wav_base64": "..."}
    {"type": "passage", "text": "...", "emotion": "tender", ..., "audio_wav_base64": "..."}
    {"type": "passage", ...}
    {"type": "end", "seconds": {"first": 0.0, ...}}

- Each passage is a complete WAV file. Play them one straight after the other: the pauses between them are
  already inside, and the volume is evened out.
- `filler` is a short "mmh" or "let me think", sent at most once, when the first passage takes longer than 0.7 seconds. Play it
  at once and the first passage after it. It is not part of the reply, so a client may also ignore it. It never comes for `say`,
  and **Quick start** on the Attitude page turns it off. Without it, every passage is a whole line: later, but with fewer joins.
- `seconds.first` is how long the listener waited for the first passage, and `seconds.filler` for the filler.
- While the listener is waiting, with **Quick start** on, speech of a plausible length is sent without listening to it first, because
  that check takes as long as speaking. Once there is some speech in reserve, passages get longer and are checked again.
- If something fails after the start, the last line is `{"type": "error", "detail": "..."}` instead of `end`. What came
  before it is still good. A stream that stops without either line was cut off.
- Close the connection to stop: the service stops thinking and speaking, and remembers only what it had already said.

In Python:

    with httpx.stream("POST", "http://127.0.0.1:8100/v1/converse?format=stream", content=audio, timeout=300) as r:
        for line in r.iter_lines():
            event = json.loads(line)
            if event["type"] == "passage":
                play(base64.b64decode(event["audio_wav_base64"]))

### Other endpoints

| Request | |
|---|---|
| `WS /v1/live` | A whole conversation over one connection, with sound in both directions |
| `POST /v1/reply` | Same as `converse`, but takes text: `{"text": "...", "language": "Italian"}`. Supports `format` and `X-Session-Id` |
| `POST /v1/listen` | Takes speech like `converse` and returns only `language`, `text`, `emotions`, `delivery` and `sounds`. Nothing is answered or remembered |
| `POST /v1/say` | Speaks a text as given, up to 6000 characters. A line can start with its own tone, such as `[sad]`: `{"text": "...", "language": "English", "emotion": "joyful"}`. Optional: `voice`, `delivery` (`stable`, `expressive` or `dramatic`), `samples` (`generated` or `human`), `format` |
| `GET /v1/profile` | The character in use, the defaults and the possible choices |
| `PUT /v1/profile` | Saves a whole character, in the form that `GET` returns under `profile` |
| `DELETE /v1/profile` | Goes back to the defaults |
| `GET /v1/status` | Health of every part, timings and recent requests. `state` is `ok`, `warn` or `fail` |
| `POST /v1/check` | Speaks, listens and thinks once. Takes as long as a reply |
| `GET /v1/activity` | For the dashboard: one JSON object per line. First the parts of the system (`type: map`), then the last 300 steps (`past: true`), then each new step as it happens (`type: step`, with `request`, `kind`, `node` and `on`). Steps, tool names, tones and timings only. At most 8 viewers at once |
| `DELETE /v1/session` | Forgets the conversation named in `X-Session-Id` |
| `POST /v1/context` | Registers a program's skills and tools. See [Tools and skills](#tools-and-skills) |
| `POST /v1/tool-result` | The result of a `tool_call` event from a stream |
| `GET /health` | Answers once the models are loaded. Lists the languages |
| `GET /docs` | Interactive documentation |

### Errors

Errors are JSON: `{"detail": "..."}`.

| Code | Meaning |
|---|---|
| 400 | Not usable audio |
| 401 | Wrong or missing key |
| 403 | Sent by another website's page. See [Security](#security-and-privacy) |
| 404 | No such session (only when deleting), an unknown or expired context, or a tool result nobody waits for |
| 408 | An upload stopped for 20 seconds |
| 413 | Too large or too long |
| 422 | No speech, an unsupported language, or an invalid value |
| 502 | The language model or the speech generation failed |
| 503 | Queue full. Wait for `Retry-After` seconds |

### Examples

Python:

    import httpx

    with open("question.wav", "rb") as f:
        r = httpx.post("http://127.0.0.1:8100/v1/converse", content=f.read(),
                       headers={"X-Session-Id": "a-long-random-id"}, timeout=120)
    r.raise_for_status()
    open("reply.wav", "wb").write(r.content)
    print(r.headers["X-Language"], r.headers["X-Emotion"])

JavaScript, from a server:

    const r = await fetch("http://127.0.0.1:8100/v1/converse", {
      method: "POST", body: audio, headers: { "X-Session-Id": sessionId },
    });
    if (!r.ok) throw new Error((await r.json()).detail);
    const wav = await r.arrayBuffer();

Pages on other websites cannot call it directly, because it sends no CORS headers. Go through your own backend, which also keeps
the key out of the page.

## Tools and skills

For web searches, page reading, local files or MCP, [configure the worker](#optional-tool-worker) on the voice service.
It needs no client registration. For robot actions, see the [robot guide](../../docs/guides/voice-tools.md).

Programs that use the service can give it their own **skills** (instructions and documents, in markdown) and **tools** (functions,
as in the OpenAI API). Then the voice can answer questions about their data, while it stays in charge of how things are said.

    POST /v1/context  {"skills": [{"name": "orders", "description": "Order status for our shop", "content": "..."}], "tools": [...]}
    → {"context": "c_3f9a…"}

Send that id as `X-Context-Id`, or as `"context"` in the live `hello`.

- **Two layers.** The voice gets only a menu, one line per skill and tool, so small talk is as fast as before and the mood
  handling stays the same. When an answer needs facts, it asks a **helper**, which gets the full skills and tools, calls the
  tools and returns plain facts. Meanwhile the voice says a few words only where a person would, otherwise a thinking sound fills
  the wait. Then it speaks the facts in its own tone.
- **Your tools run in your program.** The service sends a `tool_call` event and waits for a `tool_result`.
  Keep credentials in your program. Return only data the voice may share. With `"helper": "client"`, your own agent finds the facts instead of a model.
- **Exact dates and sums, built in.** The voice asks a built-in clock and calculator whenever an answer needs a count of days, a
  weekday, a sum, a percentage or a unit conversion, also without any registration. Programs can add low-level tools of their own
  the same way: section 11 of the spec shows how.
- **Your own helper model, if you like.** With `"helper_model": {"url", "model", "api_key"}`, lookups go to an OpenAI-compatible
  model your program chooses, such as a faster one in the cloud or one your side runs. The voice stays on the service's model.
  `HELPER_MODEL_URLS` says which addresses are allowed.
- **Fast:** the same content always gives the same id and the same prompt, so the model reads it once and then only each new turn.
- **Trust:** skills count as instructions from your program, below the service's own rules. What people say and what tools return
  are data. Register skills from your server, never from end users.

The details are in section 11 of the [integration spec](integration/SPEC.md#11-tools-and-skills), and the reasons and
measurements in [research/tools-and-layers.md](research/tools-and-layers.md).

**Checking a model:** `python -m voice_service.modelcheck --url <server>/v1 --model <name> --extra '<LLM_EXTRA_JSON>'` tests
format, mood, misheard lines, not for me (whether it ignores speech that is not meant for the robot, warnings only), stressed
words, asking for facts, tool calls and time to first words, and ends with **fits**, **fits with warnings** or **does not fit**. It takes a few minutes and needs no GPU memory for the voice.

**Tests:** `python -m unittest discover tests`, with the service's own Python. They use a stand-in model and voice, so they need
neither a graphics card nor a model. Install `requirements-test.txt`. The loopback MCP test also needs the optional MCP SDK. The CI job
`voice-service` runs them on every pull request.

## Optional tool worker

The worker is off by default. It runs one Python process per call and uses the existing helper model.
It works with the dashboard, live sessions and HTTP replies, including WAV and JSON.
The service starts and stops the worker. No separate daemon or model is required.

To test local document search, run this command from the package directory on macOS or Linux.
Set `LLM_URL` to your OpenAI-compatible server's base URL including `/v1`.

```sh
VOICE_TOOL_CONFIG="$PWD/tools.example.json" python3 roboemot.py --llm-url "$LLM_URL"
```

Ask the dashboard to search local documents for `TOOL_TIMEOUT`. Restart without `VOICE_TOOL_CONFIG` to disable the worker.
Only grant tools that every caller may use. A caller's own tool takes precedence on event streams.
Sessions with a caller-provided helper model or `helper: "client"` cannot use the worker.

### Search the web

Use the included public configuration to enable both web search and page reading without an account or a host list.

```sh
VOICE_TOOL_CONFIG="$PWD/tools.web.json" python3 roboemot.py --llm-url "$LLM_URL"
```

The file contains only `{"internet":"public"}`. Try asking the voice to search the web for Python documentation.
Search sends the query to [Mwmbl](https://developer.mwmbl.org/). Its anonymous quota and search coverage are limited.
Set `BRAVE_SEARCH_API_KEY` to use [Brave Search](https://api-dashboard.search.brave.com/app/documentation/web-search/get-started) instead. Brave may charge for requests.
The worker never retries a query with a different provider.

| Configuration | Web search | Page reading |
|---|---|---|
| `{"internet":"off"}` or omitted | Disabled | Disabled |
| `{"internet":"public"}` | Enabled | Public HTTPS pages |
| `{"internet":"restricted","read_hosts":["www.python.org"]}` | Disabled | Only the named HTTPS hosts |

Search returns up to five results with titles, URLs and snippets. The helper can answer from those snippets.
To check the page itself, ask the voice to read its HTTPS URL. Look for `web_search` and `read_url` in **Activity**.
The model decides which tools to call. If the server lacks native tool calling, try `INFO_TOOLS=text`.

### Configure documents and MCP

The `internet` setting controls web search and page reading. Configured MCP endpoints have independent network access.
The following example combines restricted reading with local documents and a trusted MCP tool.

```json
{
  "internet": "restricted",
  "read_hosts": ["www.python.org"],
  "documents": ["notes.md"],
  "mcp": [{
    "url": "http://127.0.0.1:8081/mcp",
    "function": {
      "name": "catalog",
      "description": "Find a catalog entry by item number.",
      "parameters": {
        "type": "object",
        "properties": {"item": {"type": "string"}},
        "required": ["item"],
        "additionalProperties": false
      }
    }
  }]
}
```

- `read_url` accepts public HTTPS pages on port 443. Restricted mode also requires an exact match in `read_hosts`. Redirects are refused. The worker reads up to 1 MiB of UTF-8 HTML or plain text.
- `documents` grants `search_documents` access to named UTF-8 files relative to the configuration file. It searches the first MiB of each file for a case-insensitive substring.
- `mcp` grants individual tools on trusted Streamable HTTP servers. Match the server's function name and JSON schema. Use read-only tools. The worker sends no credentials.
  For MCP only, install the SDK in a separate environment with `uv venv --python 3.12 $HOME/.venvs/voice-mcp` and `uv pip install --python $HOME/.venvs/voice-mcp/bin/python mcp==1.30.0`.
  Add `"mcp_python": "/absolute/path/to/voice-mcp/bin/python"` at the top level. Otherwise MCP uses the service interpreter.

Treat the permissions file as executable configuration. Protect it from changes by callers.
The worker runs as the service user. Tool results can reach the configured models and callers.
External tools may receive conversation details or document contents through model-generated arguments.
Enabling web search, page reading or MCP makes live sessions report `llm_local: false` when the worker is available.
The robot may refuse those sessions under its privacy settings.
`TOOL_TIMEOUT` applies to each call. Cancelling the lookup task stops the worker. Disconnecting during a WAV or JSON request can leave it running until completion or timeout. A remote server may finish an operation it already received.

## Settings

The character is easiest to set in the [dashboard](#dashboard). Everything else is an environment variable, read at
startup. `roboemot.py` asks for the first few when they are not set.

| Name | Default | |
|---|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8100` | Any other host requires `VOICE_API_KEY` |
| `VOICE_API_KEY` | none | Key that clients must send |
| `HTTPS` | off | `1` serves HTTPS with a certificate made on this computer. See [HTTPS](#https) |
| `HEARING` | suggested from the GPU | Read by `roboemot.py` only: `fast` or `accurate`, like `--hearing`. See [Speed and GPU memory](#speed-and-gpu-memory) |
| `TLS_CERT`, `TLS_KEY` | none | Your own certificate and key, as PEM files. Turns HTTPS on |
| `TLS_FOLDER` | `tls` | Where the self-made certificate is kept. `roboemot.py` uses `.runtime/tls` |
| `LLM_URL` | `http://127.0.0.1:8888/v1` | OpenAI-compatible API |
| `LLM_API_KEY`, `LLM_MODEL` | none, `default` | |
| `LLM_TIMEOUT` | `30` | Seconds. `roboemot.py` uses `120` with Studio |
| `LLM_EXTRA_JSON` | `{}` | Extra request fields, such as sampling or turning thinking off |
| `PROFILE_FILE` | `profile.json` | Where the dashboard saves the character |
| `PERSONA` | a warm, helpful assistant | Who the voice is, until a character is saved |
| `VOICES_JSON` | `Female` everywhere | Voice per language, e.g. `{"English": "Male"}`, until a character is saved |
| `MAX_TAKES` | `2` | Attempts at speaking a reply well, 1 to 5. `1` is fastest. Counts until a character is saved |
| `MAX_AUDIO_SECONDS`, `MAX_UPLOAD_MB` | `60`, `20` | Largest accepted audio |
| `MAX_PENDING` | `4` | Requests in progress or waiting before answering 503 |
| `MAX_LIVE` | `8` | Live conversations at the same time. Each takes one of the places above only while it answers |
| `SESSION_TURNS`, `SESSION_MINUTES`, `MAX_SESSIONS` | `10`, `30`, `1000` | Turns remembered, idle time before forgetting, conversations kept. Also for contexts |
| `INFO_LLM_URL` | the voice's model | OpenAI-compatible API of the [helper](#tools-and-skills) that finds facts with skills and tools |
| `INFO_LLM_API_KEY`, `INFO_LLM_MODEL` | none, `default` | Only with `INFO_LLM_URL`. Without it, the helper uses `LLM_API_KEY` and `LLM_MODEL` |
| `INFO_LLM_EXTRA_JSON` | `LLM_EXTRA_JSON` without `INFO_LLM_URL`, else `{}` | Extra request fields for the helper |
| `INFO_TOOLS` | `native` | `text` describes tools in the prompt instead, for servers without tool calls |
| `INFO_DIRECT_RESULTS` | `auto` | Short tool results go straight to the voice, without the helper writing them up first, which saves a request. `auto`: when no skill has documents to apply. `on` or `off` |
| `VOICE_TOOL_CONFIG` | empty | Path to the optional [tool permissions file](#optional-tool-worker) |
| `BRAVE_SEARCH_API_KEY` | empty | Optional. Selects Brave instead of Mwmbl for public web searches |
| `BUILT_IN_TOOLS` | `clock,calculator` | Tools available to the service-managed helper for exact dates (`clock`) and sums, percentages and units (`calculator`). Empty disables these two groups. Optional worker tools have separate permissions. |
| `HELPER_MODEL_URLS` | `https://*` | Where a program may send its own helper's requests (`helper_model`): comma-separated patterns with `*`. Empty: nowhere. Add an `http://` address on your network explicitly |
| `MAX_CONTEXT_CHARS` | `16000` | Skills and tool definitions of one context together |
| `TOOL_TIMEOUT`, `MAX_TOOL_ROUNDS` | `20`, `4` | Seconds per program or worker call, and rounds of tool calls per answer |
| `TTS_ENGINE` | `higgs` | `kitten` speaks with Kitten-TTS 2 instead |
| `ASR_MODEL` | `KittenML/kitten-asr-small-enhanced` | Listening. `roboemot.py` sets it from `--hearing`. `KittenML/kitten-asr-medium-enhanced` mishears about four times less often and needs 2.5 GB more GPU memory |
| `TTS_MODEL` | `KittenML/kitten-tts-2` | Only with `TTS_ENGINE=kitten` |
| `DEVICE` | automatic | |

## The language model

Any model with an OpenAI-compatible API works. It must follow a simple format reliably and write well in every language
you need.

**Recommended: Gemma 4 26B A4B, QAT, `UD-Q4_K_XL`** (14.2 GB),
[unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF):

- It suits natural conversation in many languages, which matters more here than coding or long tasks.
- It fits next to the speech models on a 12 GB GPU. Its bulky "expert" layers can stay in RAM, because only a small part of them
  is used per word.
- QAT means Google trained it to be compressed to 4-bit, so it loses little quality. Unsloth publishes
  [one size on purpose](https://unsloth.ai/docs/models/gemma-4/qat): higher precisions were less accurate.

| Alternative | Trade-off |
|---|---|
| Gemma 4 E4B (5 GB) | Smaller and faster, but less capable |
| Qwen4 35B A3B | Newer and strong, but aimed at coding and long tasks |
| Inkling 2 Mini | Its model card warns of weaker output outside English |

`roboemot.py` applies these settings in Unsloth Studio:

| Setting | Value | Why |
|---|---|---|
| GPU memory mode, GPU layers | manual, `99` | All layers on the GPU, except their experts |
| MoE experts on the CPU | `99` (all), `0` on a Mac | Leaves GPU memory for speech at little cost in speed. A Mac has one shared memory |
| Context | `8192` | Plenty for 10 remembered turns |
| Vision | on | Not used by this service, but other apps can send images. Needs the `mmproj` file |
| Extra argument | `--no-mmproj-offload` | Keeps the vision part in RAM |
| Speculative decoding | off | Its helper model could take GPU memory too |
| Parallel replies | `1` | The whole context goes to one reply |

and starts the service with:

| Setting | Value | Why |
|---|---|---|
| `LLM_EXTRA_JSON` | `{"enable_thinking": false, "temperature": 1.0, "top_p": 0.95, "top_k": 64}` | No long pause before answering, and Google's sampling values for Gemma 4 |
| `LLM_TIMEOUT` | `120` | Room for a slow first reply |

- It does not download language models, and asks before it unloads a different one. `--replace` skips that question.
- If the right model is loaded with other settings, it offers to load it again. Studio refuses while a chat is being answered.
- Run it again after restarting Studio, because Studio does not reload the model by itself.
- To use another model in Studio, change the values at the top of `launcher/llm.py`. The sampling values are Gemma's, so
  change those too.
- Other apps can share the model at `http://127.0.0.1:8888/v1`. It writes one reply at a time, so long jobs there delay
  this service.

**Without Studio**, choose *Another server* and give its address, including `/v1`. Replies take far longer and can be
cut off when the model thinks first. If that leaves no reply, the script tries the usual ways to turn thinking off and
keeps the one that works. For anything else, set `LLM_EXTRA_JSON`.

**On a card with 16 GB or more, `--swa-full`** in Studio's extra arguments makes lookups with tools and skills about a second
faster. Gemma 4 otherwise goes back only to saved points in its memory of a prompt, and rereads up to a thousand tokens of the skills.
It costs 1.3 GB of GPU memory, though. **Not on a 12 GB card:** with Higgs and Kitten it peaked at 11.9 GB, leaving 0.4 GB free, and
a long answer at that level spills into system RAM and slows every reply several times over. Measurements are in
[research/tools-and-layers.md](research/tools-and-layers.md#measurements).

**Streaming a model from the SSD** is for models that do not fit in memory. It is slower than RAM, so it does not help
a model that fits.

## How it works

1. **Decode.** The audio becomes 16 kHz mono, whatever the format.
2. **Listen.** Kitten-ASR returns the words, the language, and the emotions, delivery and sounds it hears.
3. **Think.** The language model gets the transcript, the emotion as a hint, and the earlier turns. It answers in
   passages, one per line, each with its own tone: `[tender] I'm so sorry.` Ordinary replies are one passage. A story has
   six or more. An unusable answer is requested once more.
4. **Clean.** Markdown, emoji and unknown tags are removed, because they would be read aloud. Passages are split at a
   sentence end after 340 characters, about 25 seconds.
5. **Speak.** Higgs speaks each passage as soon as it is written, while the model writes the next one. It imitates a short
   recording of the chosen voice in the right mood. Tones that need more than that also get a tag. It runs in
   [audio.cpp](https://github.com/0xShug0/audio.cpp), a separate program that the service downloads, starts, restarts if it
   fails, and stops.
6. **Check.** Kitten-ASR listens to the result. If words are missing, or a requested sound cannot be heard, the passage is
   spoken again and the better take wins. When streaming, a missing sound is not worth a second take if the listener
   would hear a gap. If the first passage does not match its text at all, the request fails. A later one is left out.

**Languages:** English, Italian, Spanish, French, German, Portuguese, Russian, Dutch and Polish.

**Voices:** `Female` and `Male`, in every language. Neither is a real person: Higgs invented them. It copies the mood of the
recording it imitates, so each voice has six per language in `voice_service/voices/`: happy, bright, warm, sad, angry
and afraid. `higgs.py` says which tone uses which.

**Memory** is optional and needs an `X-Session-Id`. The reply always uses the language of the latest message, even if it
changes mid-conversation. A turn is remembered only once its reply has been spoken, and after an interruption only as far as it was heard. Requests in the same conversation
run in order.

**Concurrency.** One worker speaks, so requests take turns. Another listens, so people are heard while speech is being made. Run more copies on more GPUs to scale, and
send each conversation to the same copy.

## Working with emotions

- **The tone changes the voice.** The same sentence sounds clearly different when joyful, sad or angry. Words that fit the
  tone still help, so the prompt asks for them.
- **Tones:** joyful, excited, amused, proud, tender, relieved, calm, contemplative, longing, sad, ashamed, nervous, scared,
  surprised, awed, confused, stern, angry, bitter, disgusted, whispering, shouting, mundane. Every passage has one;
  anything else becomes mundane. Some are close to each other: scared and sad are both low and quiet.
- **Respond, don't mirror.** The prompt asks for tenderness towards someone sad and calm towards someone angry.
- **Samples** sets what the voices imitate. *Generated* is the same man and woman in every language. *Human* uses recordings of
  real people for Italian and English, so each of these has its own man and woman. Switch back at any time.
- **Delivery** sets how strongly it acts: *Steady*, *Expressive* or *Dramatic*.
- **Sounds:** `<laugh>`, `<sigh>` or `<sniff>`, first of all or after a sentence, as people do. Language models like to put one in
  every answer, which sounds acted. So a sound that does not go with the tone is left out, and so is one that comes less than
  about 20 seconds of speech after the last (`APART` and `GOES_WITH` in `brain.py`). The reply is checked and spoken once more if the sound is missing.
- **Stressed words:** the model can put one word of a passage between asterisks: `It was *never* your fault.` Higgs then says it
  higher, louder and longer. `say` accepts this too. Kitten ignores it. They come
  in about three answers in ten, at least 12 seconds apart (`STRESS_APART`), and never in the same passage as a sound. Models mark words of praise,
  such as *fantastic*, whatever they are told. So the stress moves to a word people lean on, as in `*so* kind`, or is left out (`stress.py`).
- **Other sounds:** Higgs also has crying, coughing, humming, sneezing, burping and screaming. They are left out: crying often
  comes out as a word or as laughter, and the rest rarely fit a conversation.
- **Only known tags are sent.** Everything else in angle or square brackets is removed, also when a caller sends it.
- **Feeling first:** before it answers, the model writes a short note that nobody hears, such as `(lonely, plays it down; needs company)`, and
  answers to that. It misreads moods far less, and the first words come about a second later. Switch it off on the Attitude page for speed; a
  short first reaction then opens each reply. The note is in the raw text of `?debug=true`, and in the conversation's memory. Leave the model's
  own thinking mode off: with Gemma 4 it took minutes.
- **Misheard words:** the model knows the transcript can be wrong. A line that makes little sense gets the likely everyday
  meaning, or a short question back, instead of a deep reading.
- **Time and limits:** each turn carries the date and time of the computer the service runs on, so it can answer "what
  time is it?". It cannot look anything up, and says so for the weather, news, timetables or prices.
- **The detected emotion is only a hint.** It is often missing and can be wrong, so the words come first.
- **The persona has the biggest effect on character.** The default is bland. Give it a name, opinions and a way of
  talking, for example: *You are Nora: quick, warm and a little dry. You have opinions, and never sound like customer
  service.*
- **Attitude works mostly through the words.** Each slider step adds one sentence to the instructions. At either end, energy
  also changes how fast it speaks. Sliders on the left ask for restraint, so several of them together make flat replies.

Why sounds and stressed words are placed this way, with the studies and measurements behind it: [research/expressive-tags.md](research/expressive-tags.md).

To change the prompt, edit the top of `brain.py`. A new tone or sound goes into `brain.py` and, with its tag, into `higgs.py`
and `kitten.py`. A new sound also needs an entry in `SOUND_HEARD_AS` in `speech.py`.

## Speed and GPU memory

Typical on an RTX 4070 SUPER (12 GB) with 64 GB of RAM and the recommended model:

| Step | Time |
|---|---|
| Listen | about 1 s |
| Think | about 2 s |
| Speak | about 0.4 times the length of the reply, including the check |
| **Short reply** | **about 5 s** |
| **Long answer, streamed** | Starts like a short reply. The rest is ready faster than you can listen to it |

| GPU memory | |
|---|---|
| Listening and speaking | about 7 GB, up to 8 GB in a long conversation |
| The same with the medium speech recogniser | about 9.5 GB, up to 10.5 GB |
| Language model, experts in RAM | about 2.2 GB, up to 2.5 GB |

**Sharing the GPU.** `roboemot.py` reads how much memory the GPU has, suggests the quickest setup that fits and, when two
fit, asks which one to use. `--hearing fast` or `--hearing accurate` chooses without asking, and `--gpu-layers` still
decides where the language model runs.

| GPU memory | Suggested | Also offered |
|---|---|---|
| 14 GB or more | Medium speech recogniser, language model on the GPU | Small recogniser |
| 11 to 13 GB | Small speech recogniser, language model on the GPU | Medium recogniser with the language model in RAM: about four times fewer misheard words, first words about half a second later |
| Less than 11 GB | Small speech recogniser, language model in RAM | |
| A Mac, or no NVIDIA GPU | Small speech recogniser, as before | |

Medium with the language model on a 12 GB GPU does not fit: the memory overflows into system RAM and first words take
several times longer. With another language model server, only the speech recogniser is chosen, by the GPU memory free at
that moment.

To make it faster:

- Choose short replies in the dashboard. They are written and spoken sooner.
- Set the attempts to 1 to skip the second one. Few replies need it.

Use `?format=stream` for anything that may be long. The other formats wait until everything is spoken, which for a story
takes a minute or more, so give them a generous timeout.

## Security and privacy

- It listens only on this PC by default. Any other `HOST` requires `VOICE_API_KEY`.
- Without a key, requests from pages on other websites are refused, so a site open in your browser cannot use the
  service or change its character. The dashboard then works only on this PC's own address.
- Anyone with the key can also change the character and see the status. There are no separate admin rights.
- A key that `roboemot.py` makes is shown once in the terminal. Keys are never written to a file.
- Without HTTPS, traffic is not encrypted, the key included. Use [HTTPS](#https) on a network you do not fully trust.
- Anyone with the key can continue or delete a conversation if they know its id. If clients share a key, use long
  random ids.
- The service omits transcripts, skills, tool arguments and results from its logs. Voice and helper models may receive this data.
  A lookup also sends the helper up to two earlier turns, including unrelated conversation. Check each provider’s logging policy.
- [Worker permissions](#optional-tool-worker) apply across callers. Web and MCP requests may disclose conversation details.
  A local model alone does not guarantee a local session.
- Conversations stay in RAM, never on disk. They expire when idle, and a restart clears them.
- Incoming files are opened only as plain audio. Playlist formats, which could make the decoder open other files or
  addresses, are refused.
- `roboemot.py` keeps its files in one folder to stay tidy. It is not a security sandbox.

### HTTPS

    python roboemot.py --https

It also asks when other devices can reach the service. The service then makes a certificate signed by itself, for
`localhost`, this computer's name and its network addresses, and keeps it in `.runtime/tls`. It encrypts all traffic,
and lets browsers on other devices use the microphone on the Test page.

- **Browsers warn about it once**, because nobody vouches for it. Check that the SHA-256 fingerprint they show matches the
  one in the terminal, then continue (Advanced, then Continue or Accept the risk). To avoid the warning, install `cert.pem`
  as trusted on that device. That is safe for this certificate alone, because it cannot sign others.
- It is made again, and browsers warn again, when this computer gets another network address or the certificate has
  less than 30 days left. It lasts 825 days, the most that Apple devices accept. `roboemot.py clean` deletes it too.
- **With your own certificate**, for example from your company or Let's Encrypt, set `TLS_CERT` and `TLS_KEY`.
- **Programs** that call the service trust that `cert.pem` only. See Connection in [integration/SPEC.md](integration/SPEC.md).
- `key.pem` is the secret half. It never leaves this computer, and on macOS and Linux only you can read it.

## Limits

- One character at a time, shared by all callers.
- Nine languages and two voices. One speaker per recording is assumed.
- Very short clips can be assigned the wrong language. Pass `?language=` if you know it.
- Recordings up to 60 seconds by default. The service listens to a turn when it is over, so there are no
  partial transcripts.
- Hands-free talking needs the browser to remove the reply's own sound from the microphone. Over remote desktop or with loud
  speakers that can fail, and the voice then interrupts itself. Use headphones, or turn off interrupting.
- Numbers and dates are best written as words. The prompt asks the language model for that. With `/v1/say` it is up to you.
- The service has only been run on Windows. Everything it needs exists for Linux and Apple Silicon Macs, but it has not
  been run there, so expect to check the first start.
- Keep `transformers` at the pinned version: speech recognition in `kittenml` 0.9.9 crashes on 5.27.

## Troubleshooting

Start with **Status** in the dashboard and **Run full check**: they name the part that fails.

If a request fails, the saved "audio" file holds the error text. Open it in a text editor.

| Problem | Likely cause |
|---|---|
| The worker never appears under **Activity** | Check `VOICE_TOOL_CONFIG` in the environment that starts the service. Restart after editing the file. |
| Search works but a page fails | Use the final HTTPS URL. The reader rejects redirects, private addresses and unsupported content types. |
| 502, "answered HTTP 401" | `LLM_API_KEY` is wrong or missing |
| 502, "unreachable (ConnectError)" | The language model's server is not running, or `LLM_URL` is wrong |
| 502, "unreachable (ReadTimeout)" | The model is slow. Raise `LLM_TIMEOUT` and check that thinking is off |
| 502, "did not return a usable reply" | Thinking is on, or the model cannot keep to the format |
| The service does not start and names `profile.json` | The file was edited by hand and is not valid. Fix or delete it |
| It stops with "Higgs needs an NVIDIA graphics card" | This computer cannot run Higgs. `TTS_ENGINE=kitten` works without a GPU |
| It stops with "Higgs could not start" | Usually too little free GPU memory, or an old graphics driver |
| Out of GPU memory, or replies suddenly slow | Close other GPU apps, use `roboemot.py --hearing fast`, or run the language model in RAM: `roboemot.py --gpu-layers 0` |
| "Studio is still using its model" | A chat in Studio is being answered. Wait for it, then start again |
| The script stops without a clear reason | Add `--debug` for the full output. Logs are in `.runtime/logs` |
| The menu shows odd characters | Add `--ascii` |
| It says the folder already exists | The folder was not made by this script. Set `VOICE_HOME` to another one |
| Replies are slow | **Status** and `Server-Timing` show which step takes the time |

## Licences

- **Higgs TTS 3:** Boson AI's research and non-commercial licence. Personal use and evaluation are free, and so
  is making videos or podcasts with it if you credit Boson AI. Production use, offering it as an API, or building it into a
  product or service needs a separate licence. Artificial speech must be disclosed where the law asks for it.
- **audio.cpp**, the engine that runs Higgs: Apache 2.0.
- **Human samples:** the Italian ones are in the public domain. The English ones are CC BY-NC 4.0, so not for commercial use.
  Sources are in `voice_service/voices/human/CREDITS.md`. For a product, use *Generated*, or record people who agree to it.
- **Kitten-TTS 2**, only with `TTS_ENGINE=kitten`: Stellon Labs Community License. Free until $1M in revenue or funding, with attribution rules if you
  distribute a product built on it.
- **Kitten-ASR Small Enhanced:** Apache 2.0, according to its model card.
- **Dashboard and terminal:** `@sondalab/ui-kit` and `sondalab-palette` are MIT. Its fonts are under the SIL Open Font License, included next to them.
- **Language model:** its own licence applies. Check it before commercial use.

Read the current terms on each model's page before releasing a product.
