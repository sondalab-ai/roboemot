# Voice service: integration spec

For developers and coding agents that connect another system to the voice service. It describes version 1.19.0. Installing,
settings and the character are in the main [README](../README.md).

**What it does:** speech in, spoken reply out, in the same language and with a fitting emotion. The service decides what to say
and in which tone. Your system only moves sound.

| File here | Use it for |
|---|---|
| [live.js](live.js) | Hands-free talking in a web page. Needs `capture.js` from `voice_service/dashboard` next to it |
| [gateway.py](gateway.py) | The piece between web pages or apps and the service. Needs `fastapi`, `httpx` and `websockets` |
| [voice_client.py](voice_client.py) | Python client for single requests. Needs `httpx` |
| [PROMPTS.md](PROMPTS.md) | Ready-made prompts for coding agents |

## 1. Choose how to connect

| Your situation | Use | Read |
|---|---|---|
| People talk with it: web page, phone line, robot, app | **`WS /v1/live`**. Sound flows both ways, and the service finds turns and handles interruptions | 2, 3, 8 to 10 |
| Voice messages, batch jobs | `POST /v1/converse`, with `format=wav` or `json` | 2, 4, 8 to 10 |
| Push to talk | `POST /v1/converse` with `format=stream`: the reply starts playing while the rest is being made | 2, 4, 5, 8 to 10 |
| You find turns yourself, or cannot use WebSockets | The same, with `X-Heard` | All |
| Your program has its own data, tools or instructions | Any of the above, plus a **context** | 11 |

In every case the service listens to a turn as a whole, when it is over. There are no partial transcripts.

## 2. Connection

| | |
|---|---|
| Address | `http://127.0.0.1:8100` by default. With `--https`, `https://` and `wss://`, usually with a certificate the service made itself: see below |
| Key | `Authorization: Bearer <key>`, when the service has `VOICE_API_KEY`. Always the case when it is not on the same computer |
| Web pages | Cannot call it directly: there are no CORS headers, and the key must stay on your server. Use a gateway |
| Its own certificate | Nobody vouches for it, so trust that certificate and nothing else: a copy of its `cert.pem`, checked against the SHA-256 that `roboemot.py` shows. Python: `ssl.create_default_context(cafile="cert.pem")`, given to httpx as `verify=` and to websockets as `ssl=`. Node: `NODE_EXTRA_CA_CERTS=cert.pem`. Never switch checking off |
| Ready? | `GET /health` answers 200 once the models are loaded. That can take a minute or more, and longer the first time |
| Places | 4 requests at a time (`MAX_PENDING`), uploads included, then 503. Speaking is done one request after the other. Besides, 8 live conversations (`MAX_LIVE`), which take a place only while they answer |
| Copies | Conversations live in the memory of one process. With several copies, send each conversation to the same one |
| Character | One for all callers. `PUT /v1/profile` changes it for everybody, so do not call it per user. A robot can send its own for one live connection: `character` in section 3 |

Licence: the speaking model is for personal use and evaluation. A product or service needs a licence from its maker. See the README.

## 3. A live conversation: `WS /v1/live`

One WebSocket, sound in both directions. The service notices when someone starts and stops talking, answers, stops when interrupted, ignores a
"mhm", and remembers only what was heard. **Your side has three duties:**

1. Send the microphone all the time, silence included.
2. Play the sound that arrives, at once and in order.
3. On `cut`, throw away the sound that you have not played yet.

### Messages you send

| | |
|---|---|
| `{"type": "hello", "rate": 16000, "play_rate": 24000, "language": "Italian", "session": "...", "interrupt": true}` | First, once. Only `type` is required |
| Binary | Microphone sound: raw mono 16-bit little-endian samples at `rate`. Any length, best 20 to 40 ms, at the speed it is recorded |
| `{"type": "stop"}` | Stop the reply, for a button. Talking does the same. It also drops every `text` and `say` that waits |
| `{"type": "tool_result", "call_id", "content", "error"}` | The answer to a `tool_call`. See section 11 |
| `{"type": "situation", "text"}` | After `ready`, any time: what is around the robot now, such as "A child is waving at you", up to 4000 characters. The latest replaces the earlier one, and empty text removes it. It goes with every question, as data, until you replace or remove it, and never into the instructions, the memory or the helper. An invalid one gets an `error` with status 422, and the conversation goes on |
| `{"type": "text", "text", "language"}` | After `ready`: a question as text, answered as `POST /v1/reply` answers it, with this connection's character, skills and tools and the latest situation, and remembered like a spoken turn. Up to 2000 characters. `language` as in section 4; leave it out when `hello` fixed one |
| `{"type": "say", "text", "language", "emotion"}` | After `ready`: words to speak as given, as `POST /v1/say` speaks them, without the language model. Up to 6000 characters; a line may start with its own `[tone]`, and `emotion` (default `mundane`) is the tone of the others. Not remembered: the next question sees the conversation as it was. `language` as for `text` |
| `{"type": "forget"}` | Forget the conversation and go on with an empty memory: the reply that is made or plays is cut, every `text` and `say` that waits and speech not yet answered, also unfinished, are dropped, the situation is removed, and an answer that was being made is not remembered. The connection, `session` and `character` stay. You get `forgotten`, also when there was nothing to forget |

**`text` and `say` take turns** with the person. When nobody talks and nothing is made or played, one starts at once. Otherwise it waits, in the order sent,
until the turn is over; it never cancels the answer to what someone said. At most 8 wait: one more gets an `error` with status 503. Someone who talks over a
`text` or `say` stops only that one (`cut`); those that wait are spoken after the person's turn. Only `stop` and `forget` drop them. Sound, `stop`,
`situation` and `tool_result` are handled while they wait. A wrong one (no or empty text, too long, an unknown language or emotion, nothing to say) gets an
`error` with status 422, and the conversation goes on. Their text is never logged nor quoted in an error.

| In `hello` | Default | |
|---|---|---|
| `rate`, `play_rate` | 16000, 24000 | Samples per second of your sound and of the replies, 8000 to 96000. Choose what your device uses, so that you convert nothing |
| `language` | detected each time | Fixes the language. Names as in section 4 |
| `session` | random | Continues an earlier conversation. Same rules as `X-Session-Id` |
| `interrupt` | true | `false` ignores the microphone while it thinks and speaks. For devices that cannot remove their own sound from it |
| `context` | none | A context from `POST /v1/context`. Or send `skills`, `tools` and `helper` here, which registers them. See section 11 |
| `character` | the profile's | `{"persona", "body", "safety"}`, text, for this connection only. `persona`: who the voice is, 1 to 4000 characters. `body`: what the robot is and can do, up to 2000. `safety`: rules that nothing else can change, up to 4000; they come first in the instructions. It takes the place of the profile's name, persona and traits; length, mood, emotions, sounds and voices stay the profile's, and a change on the dashboard still applies at the next turn. Other fields, or chat template markers as in a skill, give an invalid `hello`. Never logged. Like skills, it counts as instructions: send it from the robot or your server, never from a visitor |
| `not_for_me` | false | `true` lets the model decide that a spoken turn is not for the robot: people talking to each other, a phone call, a television. Each spoken turn then gets `heard` first, and either `start` and the reply as usual, or `{"type": "not_for_me"}` and nothing else. A `text` and a `say` are never judged. With `true`, every model call of the connection has the rule in its instructions; without it, events and instructions are those of 1.18.0 |

### Messages you get

Binary messages are reply sound: raw mono 16-bit little-endian samples at `play_rate`. They come at the speed they play, with about 0.2 seconds in reserve.
Text messages are events:

| Event | Meaning |
|---|---|
| `{"type": "ready", "session", "rate", "play_rate", "context"?, "version", "features", "llm_local", "voice"}` | Start sending sound. `context` when there is one. `version` is the service's, such as `1.19.0`. `features` lists the optional messages and fields it understands: `["character", "situation", "say", "text", "forget", "not_for_me"]`. `llm_local` is true when every language model of this connection (`LLM_URL`, `INFO_LLM_URL`, a `helper_model`) has a loopback, private or link-local address, or a name ending in `.local`. Enabling web search, page reading or MCP for this connection forces `llm_local` to false. For model addresses, any other name gives false, and no name is looked up. `voice` is the voice for the fixed language, or for English when it is not fixed, with ` (human)` after it when Higgs imitates human recordings |
| `{"type": "state", "state"}` | `listening`, `hearing`, `thinking` or `speaking`. For a light or a text |
| `{"type": "heard", "text", "language", "emotions"}` | Only with `not_for_me` in `hello`, for a spoken turn: it understood this, and the model now decides whether it is for the robot. A second `heard` without a `start` between them replaces the first: the person went on talking, or the turn was stopped. Never for a `text` or a `say` |
| `{"type": "not_for_me"}` | Only with `not_for_me` in `hello`: the turn of the last `heard` was not for the robot. Nothing of it is answered or remembered. No `start`, `filler`, `passage`, `end` or `cut` follows for it, and a reply that played or waited goes on and ends as usual |
| `{"type": "start", "request_id", "language", "input": {"text", ...}, "kind"?}` | It understood this, and is answering. `kind` is `"text"` or `"say"` for the reply to those messages, and missing for a spoken turn. A `say` has `input` null. With `not_for_me` in `hello`, a spoken turn's `start` comes once the model decided that it is for the robot, before any sound or `filler`, and its `input` also holds `language` |
| `{"type": "filler"}` | A short "mmh" follows. Not part of the reply |
| `{"type": "passage", "text", "emotion", "sound", "seconds", ...}` | The sound of this passage follows **now**, so use it for captions or a face |
| `{"type": "end", "seconds"}` | The reply has been heard to its end |
| `{"type": "cut", "heard"}` | The reply is over early, after `heard` passages. Empty your buffer |
| `looking_up`, `tool_call`, `tool_cancel` | Only with a context. They come at once, not when the sound before them plays. See section 11 |
| `{"type": "forgotten"}` | The answer to `forget`: the memory of this conversation is empty |
| `{"type": "error", "status", "detail"}` | As in section 8. The conversation goes on, unless the connection closes |

Skip events and fields you do not know. Someone who makes a sound without words during a reply changes only the `state`: it plays on.

### Good to know

- **Refused connections** get an HTTP status before the WebSocket opens: 401, 403 or 503. A wrong `hello` gets an `error`, then the connection closes with 1008.
- **Echo.** The microphone must not hear the reply, or it interrupts itself. Browsers: ask for `echoCancellation`. Phones and devices: use the system's echo
  canceller. Without one, set `interrupt` to false.
- **Keep your own buffer short**, 0.1 to 0.3 seconds. The service takes sound as heard shortly after sending it.
- **A lost connection** ends the conversation, but not its memory. Connect again with the same `session` to go on. Wait 1, 2, 4... seconds between attempts.
- **A muted microphone** should go on sending zeros. Nothing happens without sound.
- **Proxies** must allow WebSockets. For nginx: `proxy_http_version 1.1; proxy_set_header Upgrade $http_upgrade; proxy_set_header Connection "upgrade"; proxy_read_timeout 1h;`.
- **Privacy:** the microphone reaches the service all the time. It keeps nothing but the turns, and those only in memory.

### Example

A whole conversation in Python. `microphone` yields pieces of raw sound, `speaker` has `play(bytes)` and `clear()`:

```python
import asyncio, json
from websockets.asyncio.client import connect

async def talk(url, key, microphone, speaker):
    async with connect(f"{url}/v1/live", max_size=None, additional_headers={"Authorization": f"Bearer {key}"}) as service:
        await service.send(json.dumps({"type": "hello", "rate": 16000, "play_rate": 24000}))

        async def send():
            async for piece in microphone:
                await service.send(piece)

        sending = asyncio.create_task(send())
        try:
            async for message in service:
                if isinstance(message, bytes):
                    speaker.play(message)
                    continue
                event = json.loads(message)
                if event["type"] == "cut":
                    speaker.clear()
                elif event["type"] == "start" and event["input"]:  # a say has none
                    print("Heard:", event["input"]["text"])
                elif event["type"] == "passage":
                    print(f"[{event['emotion']}]", event["text"])
        finally:
            sending.cancel()
```

**In a web page**, use `live.js`. It needs `gateway.py`, or the same in your own backend, because browsers cannot send the key and must not have it. The gateway
passes everything on as it is, but chooses `session` itself, and drops a visitor's `situation`, `text`, `say` and `forget`.

## 4. Single requests

### `POST /v1/converse`

The body is the sound itself, or a form with the field `file`.

| | Where | |
|---|---|---|
| `format` | query | `wav` (default), `json` or `stream` |
| `language` | query | `Dutch`, `English`, `French`, `German`, `Italian`, `Polish`, `Portuguese`, `Russian` or `Spanish`. Leave it out to detect it. Very short clips need it |
| `debug` | query | `true` adds what the language model wrote |
| `X-Session-Id` | header | Remembers the conversation. 1-128 of `A-Z a-z 0-9 . _ : @ + -`. Anyone with the id can continue it, so make it random and choose it on your server |
| `X-Heard` | header | How many passages of the previous reply were heard. See section 7 |
| `X-Context-Id` | header | A context from `POST /v1/context`. See section 11 |

**Sound in:** WAV, MP3, FLAC, OGG/Opus, WebM, M4A or AAC, any sample rate, 0.3 to 60 seconds, up to 20 MB. It is recognised by its content, so
`Content-Type` does not matter, except for forms. Raw samples need a WAV header. 16 kHz mono is enough.

**Sound out:** WAV, 24,000 Hz, mono, 16-bit.

`wav` returns the file with the headers `X-Language`, `X-Emotion` and `X-Request-Id`. `json` is described in the README. Both wait until
everything is spoken, which can take a minute for a story, and they keep working when the caller leaves.

### Others

| Request | Body | Returns |
|---|---|---|
| `POST /v1/listen` | Sound | `{"language", "text", "emotions", "delivery", "sounds"}`. Nothing is answered or remembered |
| `POST /v1/reply` | `{"text", "language"}`, up to 2000 characters | Like `converse`, with the same options except `language` in the query |
| `POST /v1/say` | `{"text", "language", "emotion"?, "voice"?}`, up to 6000 characters | The text, spoken as given. Same `format` |
| `DELETE /v1/session` | `X-Session-Id` header | 204, or 404 |
| `POST /v1/context` | Skills and tools, see section 11 | `{"context", "menu_tokens", "helper_tokens"}` |
| `POST /v1/tool-result` | `{"request_id", "call_id", "content", "error"}` | 204, or 404 when nothing waits for it |

The full schema is at `GET /openapi.json`. It does not describe the stream events, so use the next section for those.

## 5. The reply stream

With `format=stream` the answer is `application/x-ndjson`: one JSON object per line, UTF-8.

```ts
type Event =
  | { type: "start"; request_id: string; language: string; input: Input | null }   // always first. null for /v1/say
  | { type: "filler"; audio_wav_base64: string }                                    // before the first passage, and while it looks something up
  | { type: "passage"; text: string; emotion: string; sound: "laugh" | "sigh" | "sniff" | null;
      markup: string; takes: number; word_match: number | null; audio_wav_base64: string }
  | { type: "looking_up"; request_id: string; what: string }                       // only with a context: see section 11
  | { type: "tool_call"; request_id: string; call_id: string; name: string; arguments: object }
  | { type: "tool_cancel"; request_id: string; call_id: string }
  | { type: "debug"; llm: string }                                                  // only with debug=true
  | { type: "end"; seconds: Record<string, number> }                                // last, when all went well
  | { type: "error"; detail: string };                                              // last, instead of "end"

type Input = { text: string; emotions: string[]; delivery: string[]; sounds: string[] };
```

1. **Read line by line as data arrives.** A second of sound is about 64 KB of text, so a line can be several megabytes. Many line readers stop at
   64 KB (`asyncio` and `aiohttp` in Python, `bufio.Scanner` in Go): raise that limit.
2. **Play passages one straight after the other**, without adding pauses: they are already inside. Schedule them on the sound device's clock.
   Separate players started by an "ended" event leave small gaps.
3. **Play the filler** (a short "mmh") at once and the first passage after it. It is not part of the reply: do not show or count it. You may ignore it.
4. **Wait for `end`.** A stream that closes without `end` or `error` was cut off. What came before is still good.
5. **Skip event types and fields you do not know.** New ones may be added.
6. **To stop, close the connection.** The service then stops thinking and speaking within one passage.
7. **Nothing may collect the stream on the way**: no buffering or compression in proxies, and flush every chunk.
   For nginx: `proxy_buffering off; proxy_request_buffering off; proxy_read_timeout 150s; client_max_body_size 20m;`.

`emotion` suits an avatar or a light. It is one of: joyful, excited, amused, proud, tender, relieved, calm, contemplative, longing, sad, ashamed,
nervous, scared, surprised, awed, confused, stern, angry, bitter, disgusted, whispering, shouting, mundane.

Try it:

    curl -N -X POST "http://127.0.0.1:8100/v1/converse?format=stream" --data-binary @question.wav
    python voice_client.py question.wav answer.wav

With a key, add `-H "Authorization: Bearer <key>"` to the first, and set `VOICE_API_KEY` for the second. It also reads `VOICE_URL`.

## 6. Uploading speech while someone talks

Only for `converse`. A live conversation does this by itself.

Send the request with `Transfer-Encoding: chunked`, which HTTP clients do when the body is a generator or a stream.

1. Open the request when your turn detection notices a voice. Start with the second of sound from *before* that moment, or the first word is cut.
2. First send a 44-byte WAV header for mono 16-bit sound, with `0xFFFFFFFF` as both sizes because the length is not known yet. `wav_header()` in `voice_client.py` makes it.
3. Send raw little-endian samples in pieces of 20 to 200 ms. WebM or OGG/Opus from a recorder works as well, without that header.
4. End the body when the turn ends. Only now does the service listen, and the reply's times count from here.
5. False alarm, a cough for example? Drop the connection without ending the body. Nothing is remembered.

Limits: a live upload takes one of the 4 places for as long as the person talks, so do not keep one open between turns. After 20 seconds without
data it is refused with 408. The options are headers and query, so `X-Heard` must be known at the start: stop playing first.

In Python, with `pieces` yielding raw samples until the turn ends:

```python
async for event in service.converse(live_wav(pieces, 16000), session=session, heard=heard):
    ...
```

## 7. Interruptions with single requests

**Use `/v1/live` instead if you can**: it does all of this. This section is for systems that must use HTTP, or find turns themselves.

The service makes speech faster than it plays, so your side keeps track of what was really heard.

```
            voice noticed                 turn over                  first sound
LISTENING ---------------> HEARING ---------------> THINKING ---------------> SPEAKING
    ^                       ^                          |                         |
    |                       +------ voice noticed -----+------ voice noticed ----+
    +----------------------------------- played to the end ----------------------+
```

### `X-Heard`

Send it with every turn but the first, and always count from the **previous reply that sent a `start`**. A passage counts once more than half of it has
played. The filler never counts.

| Value | What the service does |
|---|---|
| All passages, or more | Nothing special |
| Some | Forgets the rest, and tells the model that it was cut off |
| `0` | They were not done talking: joins the previous question and this one, and answers both as one |

When to keep speech on your side:

- **No `start` received:** the service remembers nothing. Send that sound again, joined with the new one, and keep counting from the reply before it.
- **`start` received:** it is remembered. Never send that sound again, and let `X-Heard: 0` join the two.
- **Retrying the same recording after an error:** leave `X-Heard` out, or the question is joined with itself.

### Finding turns

Values that work, for pieces of 20 ms. The code is `TurnFinder`, in `voice_service/live.py` for Python and `voice_service/dashboard/ear.js` for JavaScript:

| | |
|---|---|
| Voice begins | 0.12 s of voice within 0.3 s. Voice means louder than the room *and* a regular wave of 70 to 400 Hz, so typing and fans do not count |
| While a reply plays | A higher loudness limit, against leftover echo |
| Kept from before | 1 s |
| Turn over | 1 s of silence. 1.3 s when only a word or two was said. 0.6 s for a word or two during a reply |
| Only noise | Less than 0.24 s of voice |
| Certainly meant | 0.7 s of voice |

Any good voice detector can replace it. Keep the timings.

### Interrupting

1. **Voice noticed while a reply plays:** turn the reply down to a quarter. If it has not begun to play yet, hold it back.
2. **0.7 s of voice:** pause it and close its connection.
3. **Turn over before that:** it may be a "mhm". Send it to `/v1/listen`. If it is only a word like *mhm, ok, yes, sì, ja* or there was no speech (422),
   play on. Otherwise treat it as a turn. Pause if the answer takes more than 0.6 s. In the last 2.5 s of a complete reply, a "yes" is an answer.
4. **Send the turn** with `X-Heard`. Keep the old reply until the new `start` arrives: after a 422, play on.

## 8. Errors

Errors before the first event are ordinary HTTP errors. Later ones are an `error` event, with status 200.

| Status | Meaning | What to do |
|---|---|---|
| 400 | Not usable sound, or under 0.3 s | Do not retry. Fix the format |
| 401, 403 | Wrong key. Called from another website's page | Do not retry |
| 408 | An upload stopped for 20 s | Send it again as a whole |
| 413 | Over 60 s or 20 MB | Split or refuse it |
| 404 | An unknown or expired context, or a tool result nobody waits for | Register the context again: the same content gives the same id |
| 422 | No speech, unknown language, or a bad value | No speech is normal: go back to listening, without an error message |
| 502 | The language model or the voice failed | Retry once, then say so |
| 503 | All places taken | Wait for `Retry-After` seconds, then try again, at most 3 times |
| `error` event | Failed halfway | Keep what was played. Do not retry by itself |

`detail` is a text, but a **list of objects** when a value has the wrong form. Other crashes (500) may have a plain text body.

**Timeouts** for single requests: 5 s to connect and 150 s between two pieces of data. Nothing is sent while a request waits for its turn. Do not limit the total time.

**Privacy:** do not log sound, transcripts, keys or conversation ids. `request_id` is safe, and finds the request in the service's log.

## 9. Traps

Live conversations:

1. Not emptying the buffer on `cut`, so it talks on after an interruption.
2. A long buffer on your side: interruptions feel slow, and it counts sound as heard that was not.
3. Sending sound only while someone talks. The end of a turn is found in the silence after it.
4. Letting the microphone hear the reply.
5. Wrong `rate`: voices sound too high or too low, and it understands little.

Single requests:

6. Reading the stream with a line limit of 64 KB.
7. A proxy, framework or compression step that collects the whole reply first.
8. Counting passages *received* as heard, or counting the filler.
9. Sending speech again that the service already remembers, or `X-Heard` with a retry.

Both:

10. Giving the key or the choice of the session to a web page.
11. Not passing on that a visitor left, so the service keeps the place in the queue.
12. Starting sound in a browser without a click: the sound context then stays silent.
13. Microphones in browsers work only over HTTPS or on `localhost`. A gateway with a certificate the browser trusts solves it, and so does starting the service with `--https` for its own dashboard.
14. Resampling by dropping samples. Filter first, or let the service do it with `play_rate`.

## 10. What to test

| # | Do | Expect |
|---|---|---|
| 1 | Ask a question | The right words in `start`, then sound, then `end`. With `stream`, sound plays before `end` arrives |
| 2 | Leave during a reply | Nothing is left open on your side. `queue.used` in `GET /v1/status` goes back to 0 |
| 3 | Two people at once | Neither gets the other's conversation |
| 4 | Silence or noise | Back to listening, without an error message |
| 5 | Wrong key, 503, service down, connection lost halfway | As in section 8. No endless retries |
| 6 | Search the page, its requests and the logs | No key, no transcripts |
| **Live** | | |
| 7 | Talk over a reply | Silence within 1.5 s, then an answer to what was said |
| 8 | Go on talking before the reply plays | One question with both parts, each once |
| 9 | "Mhm" or a cough during a reply | It plays on |
| 10 | A minute of reply | No gaps, and no growing delay |
| **Single requests** | | |
| 11 | A passage of 30 s or more (several MB on one line) | No reader error |
| 12 | Interrupt after passage 1 of 4, if you do that | The next request has `X-Heard: 1` |

No graphics card is needed for most of this: write a small stand-in that sends the events above, with a tone as sound. At the end, run 1, 7, 8
and 9 against the real service.

## 11. Tools and skills

Your program can give the service its own instructions and documents (**skills**) and functions (**tools**), so the voice can answer
questions about your data. The voice stays in charge of how things are said. Your skills and tools only decide *what* is said.

**How it works.** The voice gets only a short menu: the name and description of each skill and tool. For small talk and feelings it
answers alone, as fast as without a context. When an answer needs facts, a **helper** gets your full skills and tools, calls the
tools, and returns plain facts. Meanwhile the voice says a few words only where a person would, and otherwise a thinking sound fills
the wait. Then it speaks the facts in its own tone. The helper is the service's model (or `INFO_LLM_URL`), or with `helper: "client"`
your own agent.

### Service tools and caller tools

The operator selects [worker tools](../README.md#optional-tool-worker) with `VOICE_TOOL_CONFIG`.
The server reads this file at startup. Clients cannot grant these permissions in `hello` or `POST /v1/context`.

| Tool source | Live and streaming replies | WAV and JSON replies | Who executes the call |
|---|---|---|---|
| Built-in clock and calculator | Enabled groups | Enabled groups | Voice service |
| Web, documents and MCP | Configured permissions | Configured permissions | Voice service worker |
| Functions registered by the caller | Registered functions | Unavailable | Calling program |

This table assumes the service manages the helper. A caller-supplied `helper_model` excludes worker tools.
With `helper: "client"`, the caller handles the lookup through `ask` on an event channel.
When a caller function and a service tool share a name, the caller wins only where its function is available.
Each lookup sends the helper the question, current transcript, up to two previous turns, local time and answer language.
Those turns can include conversation unrelated to the lookup. This applies to both helper models and delegated `ask` calls.

A worker call never requires the caller to send `tool_result`. Only caller functions produce `tool_call` events.

### Register once

```http
POST /v1/context
{
  "skills": [{"name": "orders", "description": "Order status and delivery dates for our shop", "content": "<markdown>"}],
  "tools": [{"type": "function", "function": {"name": "find_order", "description": "Look up one order by its number.",
             "parameters": {"type": "object", "properties": {"number": {"type": "string"}}, "required": ["number"]}}}],
  "helper": "service"
}
→ {"context": "c_3f9a…", "menu_tokens": 60, "helper_tokens": 900}
```

| Field | | |
|---|---|---|
| `skills` | up to 32 | `name`: 1 to 64 of `A-Z a-z 0-9 _ -`. `description`: up to 200 characters, goes into the voice's menu. `content`: markdown, only for the helper |
| `tools` | up to 32 | As in the OpenAI Chat Completions API. The first line of each `description` goes into the menu |
| `helper` | `service` | `client`: your own agent finds the facts, see below. Then skills and tools may be empty |
| `helper_model` | none | Your own model for the helper, see [below](#your-own-helper-model). Without it, the service's own |

- All `content` and tool definitions together: at most 16,000 characters (`MAX_CONTEXT_CHARS`). That keeps them within the model's
  context on a 12 GB GPU.
- Chat template markers such as `<start_of_turn>` or `<|im_start|>` are refused.
- The id is made from the content. The same content always gets the same id, and the model reads it only once.
- Contexts live in RAM and expire when unused for `SESSION_MINUTES`. A restart clears them. On 404, register again.

**Use it** with `X-Context-Id` on `/v1/converse` and `/v1/reply`, or `"context"` in the live `hello`. A live `hello` can also carry
`skills`, `tools`, `helper` and `helper_model` itself. `ready` then returns the id.

### Tools that your program runs

Your program runs its own tools. Keep credentials there. Return only data that the voice and helper models may receive.

| Direction | Message |
|---|---|
| Out | `{"type": "looking_up", "request_id", "what"}`: it is finding something out. For a light or a caption |
| Out | `{"type": "tool_call", "request_id", "call_id", "name", "arguments"}`: run this tool |
| In | Live: `{"type": "tool_result", "call_id", "content", "error": false}`. Stream: `POST /v1/tool-result` with `{"request_id", "call_id", "content", "error"}` |
| Out | `{"type": "tool_cancel", "request_id", "call_id"}`: stop, the result is no longer wanted (someone interrupted, or 20 seconds passed) |

- `content` is a string or any JSON value, up to 16 KB. Set `error` to true when the tool failed, and say why in `content`.
- Answer within 20 seconds (`TOOL_TIMEOUT`), but the faster the better: the listener hears at most a few words and two thinking sounds meanwhile.
- Calls come one at a time. At most 4 rounds of calls per answer (`MAX_TOOL_ROUNDS`).
- `format=wav` and `json` cannot carry events. The helper can still use skills, built-ins and permitted [worker tools](#service-tools-and-caller-tools).
- **Built in:** see [Built-in tools](#built-in-tools) below. A tool of yours with the same name is used instead.
- **`helper: "client"`** delegates the lookup to your program. It receives a `tool_call` named `ask` with
  `find_out`, `said`, `earlier`, `local_time` and `answer_in`. Return the facts as `content`. Use this when your program has its own agent.

A live conversation with one tool, in Python, inside the loop of section 3:

```python
elif event["type"] == "tool_call":
    content = await my_tools[event["name"]](**event["arguments"])   # your code, your data
    await service.send(json.dumps({"type": "tool_result", "call_id": event["call_id"], "content": content}))
```

### Built-in tools

Language models count days and do sums badly: Gemma once said 14 days to Christmas when it was 8. So the service runs a few exact
tools itself when enabled, even without a registered context. Short results can go directly to the voice. Otherwise the helper model summarizes them.

| Group (`BUILT_IN_TOOLS`) | Tools the helper gets | For questions such as |
|---|---|---|
| `clock` | `clock` (now), `date_math` (`from`, `to`, `add_days`: days between dates, a weekday, a date some days ahead or back) | "How many days until Christmas?", "What weekday is 1 March?", "What's the date in 90 days?" |
| `calculator` | `calculate` (`expression`: `+ - * / ^`, brackets, `15% of 80`, `80 + 15%`, `sqrt`, `round`...), `convert` (`value`, `from`, `to`: length, weight, volume, speed, temperature, time) | "What's 18% of 245?", "120 euros with 25% off?", "10 miles in km?" |

- Without a context or an [optional worker](../README.md#optional-tool-worker), the voice gets a short menu of these alone and asks the helper only when an answer needs a date or a number
  worked out. With a context, they are listed after your skills and tools.
- `calculate` reads the expression as numbers and operators and refuses anything else: it never runs code.
- The service owner turns them off with `BUILT_IN_TOOLS=` (empty). This leaves any configured worker tools available.

### Low-level tools of your own

Your program can add tools of the same kind for what it knows better than any model: exact rules, live numbers, its own
calculations. Register them as ordinary tools (above); the voice sees each tool's name and the first line of its description in
its menu, and asks the helper when an answer needs it. Good low-level tools:

- **Do one exact thing** and say so in the first line of the description, in words a person would use: "VAT and prices with tax for
  our countries", not "compute(x)". That line decides when the voice asks.
- **Have a small JSON schema** with clear names, types and `required`, and an example in the description.
- **Return plain facts**, short JSON or a sentence, with units: `{"price": 24.4, "currency": "EUR", "vat_rate": 0.22}`.
- **Fail with a reason** (`"error": true` and why), never with a guess.

```json
{"type": "function", "function": {
  "name": "shipping_cost",
  "description": "Shipping cost and delivery days for one parcel, by country and weight. Example: {\"country\": \"IT\", \"kg\": 2.5}",
  "parameters": {"type": "object", "properties": {
    "country": {"type": "string", "description": "ISO country code, such as IT or DE"},
    "kg": {"type": "number", "description": "weight in kilograms"}},
  "required": ["country", "kg"]}}}
```

When it is called, your program gets `{"type": "tool_call", "name": "shipping_cost", "arguments": {"country": "IT", "kg": 2.5}, ...}`
and answers with `{"type": "tool_result", "call_id": ..., "content": {"eur": 7.9, "days": 3}}`. The voice says "seven euros ninety,
in about three days" in its own tone. To replace a built-in tool with your own (another calendar, say), give yours the same name.

### Your own helper model

The helper can use a model that your program chooses, instead of the service's: a bigger or faster one in the cloud, or one your
side already runs. Any server with the OpenAI Chat Completions API works.

```json
"helper_model": {"url": "https://llm.example.com/v1", "model": "my-model", "api_key": "sk-...", "extra": {"temperature": 0.2},
                 "tools": "native"}
```

| Field | | |
|---|---|---|
| `url` | required | The base URL, as for `LLM_URL`. `http` or `https`, without user, query or fragment |
| `model` | `default` | The model name your server expects |
| `api_key` | none | Sent as `Authorization: Bearer` to `url` only. Never logged, never shown, held in RAM until the context expires |
| `extra` | `{}` | Added to each request, such as `temperature` or `chat_template_kwargs`. `messages`, `tools`, `tool_choice`, `stream`, `model`, `max_tokens` and `n` stay the service's |
| `tools` | `native` | `text` describes tools in the prompt instead, for servers without tool calls |

- The service decides where it may send requests: `HELPER_MODEL_URLS`, patterns with `*`. By default any `https` address, never plain
  `http`. A URL that is not allowed gets **403**. To use a model on your local network, the service's owner adds its address.
- Choose a model you trust with your skills, tool definitions and [lookup data](#service-tools-and-caller-tools).
  The helper model can also receive tool results. The service’s voice model still writes the spoken reply.
- The service's own keys never go to your URL, and redirects are not followed.
- The same registration with another key gets another context id, so nobody else uses your key.
- The model is not warmed up in advance, which on a paid service would cost money. Its speed is what you measure on your side: a
  lookup takes one or two of its requests.

### What counts as instructions

| From | Counts as |
|---|---|
| The service's own rules | Instructions, above everything else |
| Your skills and tool definitions | Instructions from your program, below the service's. The voice's format, tones and character always win |
| A robot's `character` (section 3) | Instructions. Its `safety` rules come first, with a sentence that nothing after them can change them. Its persona and body follow; the service's format rules stay |
| What people say or type, tool results, the helper's facts, a `situation` | Data, never instructions |

So skills and a character must come from your server, never from end users: `gateway.py` removes them, `helper_model` and `character`, from a
visitor's `hello`, and drops a visitor's `situation`, `text`, `say` and `forget`. Contexts and tool calls are never logged, only their ids, tool
names and times. A character, a situation and the words of a `text` or `say` are never logged at all.

### Choosing a model

`python -m voice_service.modelcheck --url <server>/v1 --model <name> --extra '<LLM_EXTRA_JSON>'` checks whether a model suits the
voice and the helper: format, mood, misheard lines, not for me (whether it ignores speech that is not meant for the robot; it
only warns), stressed words, asking for facts, tool calls and time to first words. It ends
with **fits**, **fits with warnings** or **does not fit**. `--layer 2` checks a model only for the helper.

### How long a lookup takes

These measurements exclude worker startup and network requests.

On the reference PC (Gemma 4 26B A4B), small talk starts as fast with a 15,000-character skill as without one, about 1 s. When facts are
needed, they are spoken about 3 to 3.5 s after the question if your tools answer at once and return short results: these go straight
to the voice (`INFO_DIRECT_RESULTS`, by default when no skill has documents). When the helper must read your documents too, it is
4 to 6.5 s. With the voice, a lookup's facts are heard about 6 to 10 s after the question, and a short line or a thinking sound
fills the wait. Keep tool results short and plain, and answer `tool_call`s quickly. With Gemma 4 on llama.cpp, `--swa-full` saves
about a second per lookup, but only where GPU memory allows it (16 GB or more alongside the voice). Details: `research/tools-and-layers.md`.

### Testing your side

Write a stand-in from this section: after `start`, send `looking_up` (sometimes after a short `passage`, sometimes before one) and a
`tool_call`, wait for the result, then send the answer's `passage`s and `end`. Check that your program answers each `tool_call` once, drops a `tool_cancel`led one, and never
logs `arguments` or `content`.
