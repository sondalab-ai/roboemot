# Prompts for coding agents

Give your agent the `integration` folder, then paste **one** prompt. Replace what is between `< >` and delete lines that do not apply. For web pages also
copy `capture.js` from `voice_service/dashboard` into the folder.

| Prompt | Builds |
|---|---|
| [1. Backend](#1-backend-speech-in-speech-out) | A server or job that sends recordings and gets replies |
| [2. Web page](#2-web-page-hands-free) | Hands-free talking in the browser, with a gateway |
| [3. Phone, robot or app](#3-phone-robot-or-app-sound-in-both-directions) | Sound in both directions while people talk |
| [4. Review](#4-review) | A check of the result, best by a fresh agent |
| [5. Tools and skills](#5-tools-and-skills) | Lets the voice answer with our program's own data and functions |

## 1. Backend: speech in, speech out

```text
Connect <our project> to the voice service: it takes speech and returns a spoken reply.

Read integration/SPEC.md sections 1, 2, 4, 5 and 8 to 10 first. It is the contract: do not guess beyond it.

Build:
- <Where recordings come from, and where replies go.>
- For Python, copy integration/voice_client.py and use it unchanged. For another language, port it and keep its behaviour:
  it reads lines of any length, raises an error when a stream ends without "end", and stops the service when the caller stops.
- Reply format: <stream, if someone is waiting for it. wav, if it is stored>.
- One X-Session-Id per <conversation>, random and made on our server. Leave it out if no memory is wanted.
- Address and key come from the settings VOICE_URL and VOICE_API_KEY. Never put the key in code or logs.
- Follow the error table in section 8. "No speech" is a normal result, not a failure.

Rules: follow the style, HTTP library and test tools this project already has. Add no other dependencies without asking. Do not change the
voice service. Do not log sound or transcripts.

Done when: tests 1 to 6 and 11 of section 10 pass against a small stand-in service that you write from sections 4 and 5, and the
project's own tests still pass. If the real service answers at VOICE_URL/health, also send it one recording.

Finish with: the files you changed, how to run it, which tests you ran with their results, and anything you could not test.
```

## 2. Web page: hands-free

```text
Add hands-free voice conversation to <our web app>: people talk, the app answers by voice, and they can interrupt it.

Read integration/SPEC.md sections 1 to 3 and 8 to 10 first, then integration/gateway.py and integration/live.js. The service finds
turns and handles interruptions. Do not build any of that here.

Build:
1. Gateway, in our backend (<framework>): the WebSocket /voice/live as in gateway.py. If our backend is not Python, port it. Keep: the key
   stays on the server, the server chooses the session, other websites are refused, messages are passed on as they are in both
   directions, and when one side leaves, the other is closed. Replace the TODO with our sign-in check: <how users are signed in>.
   Leave out /voice/converse and /voice/listen.
2. Page: serve live.js and capture.js from one folder, not bundled into one file, because the sound worklet loads by its own
   address. Use the LiveTalk class unchanged. Start it from a click.
3. Interface: a button to start and end, and the four states listening, hearing, thinking and speaking.
   <Show the transcript: yes or no. Show the emotion of each passage: yes or no.>
   Say clearly when the microphone is blocked, when all places are taken (error with status 503), and when the connection was lost.
4. A switch "You can interrupt it", on by default. Off sets interrupt: false, for devices that hear their own sound.

Rules: follow our existing components, style and security headers. If a Content-Security-Policy exists, extend it as little as possible.

Done when: tests 1 to 10 of section 10 pass. Replace getUserMedia with a stream that plays recordings, and use a stand-in
service written from section 3. Check that the console shows no errors.

Finish with: the files you changed, how to run it, the result of each numbered test, and what only a person with a real
microphone can check, above all echo.
```

## 3. Phone, robot or app: sound in both directions

```text
Connect <our phone system, robot or app> to the voice service as a live conversation.

Read integration/SPEC.md sections 1 to 3 and 8 to 10 first. Our side only sends the microphone and plays what arrives. The service finds
turns and handles interruptions: do not add voice detection, and do not pause sending during silence.

Our sound: in <e.g. 8 kHz mu-law, 20 ms packets>, out <e.g. the same>. Echo is removed by <what, or "nothing">.

Build:
1. Sound in: packets to mono 16-bit little-endian samples, sent as they come. Set rate to our own sample rate.
   When packets are missing, send zeros in their place.
2. Sound out: set play_rate to our own sample rate. Play at once, with a buffer of 0.1 to 0.3 seconds.
   On "cut", empty our buffer and also <the phone system's or device's> own.
3. One WebSocket per <call or conversation>. Both directions run at the same time, and both end when either side ends.
   <On a lost connection: hang up, or connect again with the same session.>
4. If nothing removes the echo, set interrupt to false.
5. <What to do with events: show the state with a light, move a face with the emotion of each passage, or nothing.>

Rules: address and key come from settings. Do not log sound or transcripts. Add no dependencies besides a WebSocket client without asking.

Done when: tests 1 to 10 of section 10 pass with recordings played at normal speed, against a stand-in service written from section 3. Also run
20 conversations one after the other, and show that no task or connection is left open. Measure the delay that our side adds in each direction.

Before you write code, show me a short plan and what is unclear. Finish with the test results, the measured delays, and what you could not test.
```

## 4. Review

```text
Review the voice service integration in <path or branch>. You did not write it. Do not fix anything, only report.

Read integration/SPEC.md first. Then check, in this order:
1. Each trap in section 9 that applies: name the line of code that avoids it, or report it.
2. Each test in section 10: run it where possible. Do not trust earlier claims that it passed.
3. For a live conversation: is all sound dropped on "cut", in every buffer on the way? Is the microphone sent without a break? How
   long is the longest buffer in each direction? For single requests with interruptions instead: do the rules of section 7 hold when someone
   talks on before "start", after "start" but before any sound, and after a 422?
4. Leaks: what happens to every connection, task, timer and sound when someone closes the page or hangs up in each of the four states.
5. Secrets: the key or transcripts in code, page, requests or logs.

Report only what you can show, worst first: the file and line, what someone would notice, and how to make it happen. Say what you
could not check. If you find nothing, say so.
```

## 5. Tools and skills

Use it after one of the prompts above, when the voice should answer questions about your own data.

```text
Let the voice service answer with <our program>'s own knowledge and functions.

Read integration/SPEC.md sections 2, 8 and 11 first, then the section for how we already connect (3 for live, 4 and 5 for streams).
The voice decides how things are said. We only provide skills (instructions and documents) and tools (functions).

Build:
1. Skills: <which documents or rules, e.g. our FAQ, opening hours, return policy>. Each gets a short description for the menu, at
   most 200 characters, that says plainly what it knows. All content together stays under 16,000 characters: pick and shorten.
2. Tools: <which functions, e.g. find_order(number)>, as OpenAI tool definitions with clear descriptions and required parameters.
   They run in our code, with our credentials. The service only sees their results: return only what the person may hear.
3. Register them with POST /v1/context from our server at startup, and again on 404 (same content, same id). Send the id as
   X-Context-Id, or "context" in the live hello. Never let end users send skills or tools: they count as instructions.
4. Answer each tool_call event once, within 20 seconds, with a short JSON result, or "error": true and the reason. Stop work on
   tool_cancel. Live: send tool_result on the same connection. Streams: POST /v1/tool-result with the request_id and call_id.
   <Or, if we have our own agent: register with "helper": "client" and answer the "ask" tool with our agent's plain answer.>
   <Or, if we want lookups on a model we choose: add "helper_model" with its OpenAI-compatible url, model and api_key, read
   from our own configuration, never from code or a user. Ask the service's owner to allow its address (HELPER_MODEL_URLS).>

Rules: do not log tool arguments, results or transcripts. Keep results free of markdown tables or long lists: the voice reads them.

Done when: against a stand-in written from section 11, each tool_call gets exactly one answer, a tool_cancel stops the work, and a
404 for the context leads to one new registration. Then, against the real service, ask three questions that need our data and three
that do not, and report what was said and how long the first words took.

Finish with: the skills and tools as registered, the files you changed, and the test results.
```
