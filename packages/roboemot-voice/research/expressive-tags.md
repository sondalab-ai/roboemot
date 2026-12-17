# Laughs, sighs, stressed words, reading the mood and misheard words

What people do, what the voice model needs, what went wrong here, and what was changed in versions 1.12.1 to 1.13.1.
Written on 16 December 2026, corrected on 17 December: see [Correction](#correction).

## In short

- **Laughs and sighs:** the language model put one in **81% of its answers**, so it sounded acted. Now **12%**, and never inside a sentence.
- **Mood:** it often missed sadness behind a plain fact, a joke or "I'm fine". Now it first writes a short note that nobody hears. On sad lines it
  had not been tuned on, gentle answers went from **18 to 31 of 32**. The first words come about 1.1 seconds later.
- **The model's own thinking mode is no option:** typically about 3,000 tokens, some 200 seconds, and often no answer at all.
- **Cut-offs:** the voice sometimes stopped before a sound without punctuation in front: 6 of 16 takes of one line. With a comma 0 of 16.
- **Stressed words** are in 31% of answers. The model marks words of praise whatever it is told, so the code now moves the stress to a word people
  lean on, as in "*so* kind", or leaves it out.

## What the research says

### Laughs

| Finding | Source |
|---|---|
| A laugh on its own never came inside a phrase: 84 were at an edge, and the other 4 at the first or last position. Laughing *while* speaking is different: 33 of 90 were not at an edge. | [Batliner et al.][batliner], children talking to a robot |
| Laughs are only loosely tied to what is funny. They come before, during or after it, sometimes seconds apart. About 30% follow within 0.3 seconds. | [Tian et al. 2016][tian], French and Chinese conversations |
| People laugh at their own words more often than at the other person's. | [Tian et al. 2016][tian] |
| 36% (French) and 47% (Chinese) of laughs contain laughed speech. We cannot ask the voice for that. | [Tian et al. 2016][tian] |

So the evidence for **phrase edges** is good. The evidence for "right after the joke" is weak: that part of our rule is a choice, because a
laugh far from its reason is hard to understand in a short spoken answer.

### Sighs

| Finding | Source |
|---|---|
| 62% come from the person leading the topic, 38% from the other. | [Cash and Ginzburg 2019][cash], 100 samples of British conversation |
| The most common reason is answering, and 71% of those sighs are negative. | [Cash and Ginzburg 2019][cash] |
| Only 11% show a strong emotion. 46% of all sighs are positive, so a sigh is not always sad. | [Cash and Ginzburg 2019][cash] |
| A sigh before speaking announces what is coming and its mood. One after speaking closes the turn, often with resignation. | Hoey 2014, as summarised by [Cash and Ginzburg][cash] |

### Sniffs

A sniff before or during a turn delays it. One after a turn shows that it is over: 27 of 29 were followed by silence or the other person.
From [Hoey 2020][sniff], 70 sniffs in English conversations, mostly by phone. The study does not separate crying from a runny nose, so "close to tears" is our rule.

### Stressed words

Which word to stress depends on meaning and on what was said before, so it is hard to predict from a sentence alone
([Stephenson et al. 2022][bert]). That study covers contrast on pronouns, as in "*he* loves her". Our rule to stress
the point of a sentence and not praise builds on that idea. It was not tested there.

### Advice for speech models

| Advice | Source |
|---|---|
| Put tone, style and speed tags at the start of a sentence. Put a sound exactly where it should be heard, followed by its spelling without a space: `<\|sfx:laughter\|>Haha, ...`. All its examples with a sound start with it, apart from a tone tag. | [Higgs prompting guide][higgs] |
| The words matter most. A tag that contradicts them usually loses, and a laugh after bad news rarely sounds right. Some listeners find an expressive voice overacted and tiring. | [Cartesia][cartesia], a vendor's advice |
| Place a tag just before or after the words it belongs to, or at a natural pause, and check that it fits. | [ElevenLabs][eleven], a vendor's advice |
| When a language model added tags to texts for training data, it was told to pick one fitting tag and put it at a boundary, without changing the words. | [SynParaSpeech][syn] |
| Where a sound comes and which sound it is are separate problems. Models get the place right more often than the sound. | [Where More Than Which][where], for another model, VoxCPM2 |

**Not found:** how often a voice assistant should laugh or sigh, or a listening test of where a language model puts them.

## What was measured here

### Laughs, sighs and stressed words

Gemma 4 26B answered 36 questions, 27 Italian and 9 English, in 10 conversations, three times each: 108 answers per version. Conversation memory was
on and thinking off, with the recommended sampling. Warmth, energy and humour were at their highest, sounds, stress and quick start on.

| | 1.12.0 | 1.13.0 |
|---|---|---|
| Answers where the model wrote a sound | 87 (81%) | 15 (14%) |
| Answers where a sound was spoken, after the limits in the code | 87 (81%) | 13 (12%) |
| Answers with more than one sound | 4 | 0 |
| Sounds with no punctuation before them | 5 of 92 | 0 of 15 |
| Answers with a stressed word, as spoken | 54 (50%) | 43 (40%) |
| Stressed words that are praise or exaggeration (counted by hand) | about 15 of 59 | about 16 of 44 |

So almost all of the gain for sounds comes from the prompt. The limits in the code catch the rest.

**Stressed words on praise** could not be fixed in the prompt. Two more rules were tried on the same questions. Listing the kinds of words that may
be stressed, and banning adjectives, still gave *hilarious*, *fantastico* and *talented*. Asking for CAPITALS, as people write, made it worse: at
least 14 of 25 were words such as DELIZIOSO and MAGNIFICO. So the model's mark now only tells which sentence deserves a stress, and `stress.py`
picks the word: a word of degree right before the marked one (*so*, *così*), otherwise a word such as *never* or *tutto* nearby. Without either, the
stress is dropped. The model's choice stays when it is a word such as *you* or *today*, a number, or a thing at the end of a phrase. Result in 1.13.1:

| | Stressed words | On an adjective or feeling |
|---|---|---|
| The same 108 answers | 33, in 31% of answers | 0 |
| 145 answers in conversations not used for this | 42 | 1 (*still*) |

Both voices then spoke the 33 lines. Every stressed word was heard back, and no line was cut off. What is left is a habit: *absolutely* comes back
often in English.

The wording of the stress rule was tried out under the faulty conditions described under [Correction](#correction), so those numbers are only a
rough guide: "only when the word corrects or contrasts" gave none, "about one answer in four" 5%, "about every second answer" 55%, and "one answer
in three" with right and wrong examples 33%.

### Reading the mood

Test conversations with one line each that is easy to misread, such as "All except one. She's just asking me to buy milk", about old voicemails.
*Gentle* means that no part of the answer was joyful, excited, amused, proud or shouted. *Light* lines are funny or happy ones, where a light tone
was expected. Set A was used while developing. Set B was looked at in between. Set E was written at the end.

What was tried on the hardest lines, five times each:

| Version | Gentle, of 30 | Light, of 30 | First words after |
|---|---|---|---|
| As it was: a quick first reaction of two to six words | 18 | 23 | 1.7 s |
| Without that reaction | 21 | 25 | 2.0 s |
| Without it, with a rule that feeling comes before character | 30 | 21 | 2.0 s |
| Without it, with the note | 26 | 23 | 3.0 s |
| Without it, with the note and the rule | 30 | 19 | 3.0 s |

Then on set E, which none of them had been tuned on, four times:

| Version | Gentle, of 32 | Light, of 28 |
|---|---|---|
| As it was | 18 | 24 |
| Rule, with one more line about silly moments | 21 | 24 |
| Note | 28 | 22 |
| Note and rule | 32 | 21 |
| **Note and rule, as built into 1.13.0** | **31** | **22** |

- **The rule alone only learned the examples.** It was perfect on lines like those it was written for, and hardly helped on new ones.
- **The note alone, after which the quick reaction still followed, did not help either** (35 of 39 on set A, against 34). It read the mood
  correctly, "trying not to seem sad", and the answer joked all the same. The quick reaction fixes the tone too early.
- **The price:** it is a little more serious. Most misses on light lines are kind answers to a mishap, such as taking the wrong train.
- **Full thinking:** 34 answers that thought first used 2,984 tokens in the middle case, and 16 ran into the limit of 3,000. It was stopped there.

### Why the voice stopped halfway

The line was `Spero che la tua giornata sia stata *splendida* <laugh> come te!`, in the female voice, joyful, dramatic and fast.
Speech recognition then checked whether "come te" was spoken. 16 takes each:

| Before the laugh | Stopped early |
|---|---|
| `SPLENDIDA`, as it was sent | **6** |
| `SPLENDIDA,` | 0 |
| `SPLENDIDA...` | 1 |
| `SPLENDIDA!` | 0 |
| `splendida`, not stressed | 0 |
| `splendida,` not stressed | 0 |

So it takes both: a stressed word **and** no punctuation before the sound. The difference between 6 and 0 is unlikely to be chance (p = 0.02).

Then six lines in Italian, English and German, both voices, 8 takes each, so 96 per version:

| | Before | With punctuation added |
|---|---|---|
| Stopped early | 3 | 0 |
| Sound heard | 79 | 87 |

Both point the same way, but these two differences are small enough to be chance. One weak spot remains: the English male voice sighed audibly in
only 1 of 8 sad takes, and 2 of 8 before.

### Misheard words

Both voices said 100 everyday lines, 60 Italian and 40 English. The recogniser heard each one three ways: clean, with
strong noise (5 dB), and over a bad phone line. That gave 600 transcripts.

- **How often:** a wrong word in 7% of clean transcripts, 12% with noise and 12 to 15% by phone. Many errors change
  nothing, such as "10" for "dieci" or "mom's" for "mum's". The rest are mostly real words that sound alike: *rospo* as
  *rosso*, *Briciola* as *Briscola*, *Chi ha dipinto* as *Ti ha dipinto*.
- **The recogniser's own word scores are a weak signal**, the lowest token probability of each word, with "Mi" and "mi"
  counted together. Below 0.5 they mark 26 of 81 wrong words, and 162 of 3,323 right ones. Below 0.7 they mark 51 wrong
  and 496 right ones.
- **Showing those marks to the model did not help.** Gemma answered the 50 transcripts with a meaningful error, alone and
  without memory. Gemma also judged whether each answer fitted what was really said, or asked:

| Version | Runs | Good of 50 |
|---|---|---|
| The prompt of 1.14.1 | 3 | 14, 22, 19 |
| Unsure words marked with (?), below 0.35 | 2 | 26, 18 |
| The same, below 0.5 | 1 | 27 |
| The private note first writes what they most likely said | 1 | 19 |

The spread between runs of the same prompt is as large as any difference. The marks also helped lines that had no mark
just as much, so their small advantage is chance. A wrong word that is a real word, such as *rosso*, looks fine to the
recogniser and to the model. Only better recognition, or context the recogniser can use, would catch those. Kitten-ASR's
`context` cannot: this model only uses it to align a known transcript.

**A bigger recogniser does help.** The same 200 recordings, heard the same three ways by Kitten-ASR medium instead of
small, on this PC with an RTX 4070 SUPER (12 GB):

| | small (default) | medium |
|---|---|---|
| Transcripts with a mistake that changes the meaning, of 600 (harmless ones such as "90" left out by hand) | about 35 | about 8 |
| Word error rate | 4.3% | 2.4% |
| Time per line on the GPU | 0.49 s | 0.52 s |
| Time per line on the CPU (i9-13900KF) | 2.6 s | 3.8 s |
| GPU memory of the whole voice service | 6.9 GB | 9.3 GB |

It fixed *rospo*, *Briciola*, "che ore sono" and "Buonanotte", among others. Neither hears the tone of the generated voices
well: both found almost none of the sad or tender takes. Kitten's int8 and int4 builds only shrink the download: they are
unpacked to full size when loaded.

With Gemma on the same card, all layers on the GPU and its experts in RAM, Gemma takes about 2.4 GB and writes 43 tokens
a second. Medium then has only 0.5 GB to spare, and in a real conversation it does not fit: with long answers the card peaked at 11.9 of 12 GB, about 1.1 GB spilled into system RAM, and the first words came 4 to 18 times later (a fairy tale 37.6 s against 2.1 s). Studio's memory settings save little next to that: an 8-bit working memory (`cache_type_kv` q8_0, with flash attention) saves 0.2 GB at the same speed, a smaller prompt batch (`n_ubatch` 256) another 0.05 GB but writes 15% slower. Higgs's cache of voice references makes no measurable difference. With Gemma entirely
on the CPU (`--gpu-layers 0`) it writes 28 tokens a second, still about ten times faster than speech, and the card has
room to spare.

What did help, in 1.14.1: saying in the prompt that a transcript can be misheard, and that it should ask when a line makes
little sense. On "Senti, mi sai dire chiore sono?" it then asked back, 2 of 2 times, instead of answering "who am I".

## What was changed

| Change | Where | Based on |
|---|---|---|
| A sound comes first or after a sentence, and needs a reason. Most answers have none | `SOUNDS_RULE` in `brain.py` | Research and measurements |
| Stress for who or what, how much or when, and the fact asked for. Not for praise | `STRESS_RULE` in `brain.py` | The idea of contrast |
| The stress moves from praise to a word people lean on, or is dropped | `stress.py` | Measurements |
| A short note about the feeling before each answer. Can be switched off as **Feeling first** | `NOTE_RULE` in `brain.py` | Measurements |
| Feeling comes before character | `TALK_RULE` in `brain.py` | Measurements |
| No quick first reaction, unless the note is off | `build_prompt()` in `brain.py` | Measurements |
| A sound that does not go with the tone is left out | `GOES_WITH` in `brain.py` | Vendor advice, the lists are judgement |
| At least 250 characters, about 20 seconds, between two sounds, and 150 between two stressed words | `APART` and `STRESS_APART` in `brain.py` | Judgement |
| A stressed word and a sound never share a passage | `sparing()` in `brain.py` | Measurements |
| Punctuation is added before a sound that has none | `RUN_ON` in `higgs.py` | Measurements |

## Limits of these results

- **Nobody rated the result by ear.** "More natural" rests on the counts and on reading the answers. A blind comparison would be the next step.
- The same prompt gives somewhat different counts each time.
- The mood lines and the tones that count as right were chosen by the author of the change, not by independent listeners. The detected emotion was
  always "neutral" in the tests, so real voices give the model one more hint.
- One language model, one set of settings, mostly Italian. Other languages and calmer settings may differ.
- Speech recognition decided whether a sound was audible, and it makes mistakes.
- The studies describe people talking to each other, or children and a robot, not a voice assistant.
- The ElevenLabs page was read through a summary. Hoey's 2014 study on sighs was not available, so only its summary was used.

## Still open

1. **The same stressed words** come back, above all *absolutely* and *così*. The word lists were only tested in Italian and English.
2. **Too much sympathy for small mishaps.**
3. **Misheard words that are real words.** Kitten-ASR medium cuts them by about three quarters, but needs 2.4 GB more GPU memory.
4. **Laughing while speaking** is common in people, and Higgs has no tag for it.

## What worked when writing the rules

- **Say when, not only how often.** "Most answers have none" worked together with a reason for each sound.
- **Let the model interpret before it speaks.** A short note worked on new lines, where a rule with examples did not.
- **The share asked for is not the share you get.** So measure it.
- **Keep some lines aside that you never tune on.** Without them, the rule alone would have looked perfect.
- **Keep the limits in the code.** They hold with any language model.

## To measure it again

1. Ask the same set of questions, in conversations of several turns, at least three times with each prompt. Keep the conversation's memory on,
   and switch thinking off in the request, as the service does. Do not just cut it off in the server.
2. Count the answers with a sound, where each sound comes, and how many have no punctuation before it. `?debug=true` shows the model's raw text
   and what the voice got.
3. Speak each line at least 16 times, because a fault in one take out of three is easy to miss. Check with speech recognition that the last
   words are there.

## Correction

The first version of this document had wrong numbers for the language model, such as sounds in 94% of answers, always after the second sentence, and
stress on praise "half as often". The test script ran without conversation memory, and cut the model's thinking off in the server instead of switching
it off. On the same three lines about a cat that had died, that gave 7 of 18 gentle answers. With memory it was 16, and with thinking switched off
properly 18, even without memory. The numbers above were measured again. The tests of the voice itself were not affected.

[batliner]: https://arxiv.org/pdf/1908.11593
[tian]: https://aclanthology.org/W16-3645.pdf
[cash]: https://www.semdial.org/anthology/Z19-Cash_semdial_0007.pdf
[sniff]: https://doi.org/10.1080/08351813.2020.1712962
[bert]: https://hal.science/hal-03791472v1
[higgs]: https://huggingface.co/bosonai/higgs-tts-3-4b/blob/main/PROMPTING.md
[cartesia]: https://www.cartesia.ai/learn/text-to-speech-with-emotion
[eleven]: https://elevenlabs.io/docs/best-practices/prompting/eleven-v3
[syn]: https://arxiv.org/html/2509.14946
[where]: https://arxiv.org/pdf/2611.35660
