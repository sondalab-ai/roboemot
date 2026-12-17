# Bench: misheard words

Measures how often a speech recogniser gets a meaning wrong, on 200 recordings of everyday questions (60 Italian lines and
40 English lines, each spoken by both Higgs voices), each heard three ways: clean, with noise and as a phone call. That
makes 600 transcripts. The results are written up in `../research/expressive-tags.md`, section "Misheard words".

| File | What |
|---|---|
| `lines.py` | The lines that were recorded |
| `recordings/` | The 200 recordings, named by language, line number and voice (`It05F.wav`) |
| `compare.py MODEL OUT` | Hears every recording three ways with one Kitten-ASR model and saves the transcripts |
| `tally.py NAME...` | Mistakes that change the meaning, word error rate, and what one model fixed or broke against another |
| `small.json`, `medium.json` | Results of Kitten-ASR small and medium |
| the other scripts and JSON files | The word-confidence experiment, which brought no reliable gain |

Run the scripts with the service's own Python, with the environment `roboemot.py` sets (`launcher/runtime.py`), so the
models load from `.runtime` and are not downloaded again. Some scripts still name folders on the machine where they were
written: adjust them before running.
