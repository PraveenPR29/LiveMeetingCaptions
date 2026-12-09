# Live Captions – recognition benchmark

Measures how accurately the app turns speech into text, so any two versions (or models, or settings) can be
compared on **identical audio, identical reference transcripts and identical scoring**.

Everything runs locally with the app's own Python (`backend\.venv` in development).

## What is measured

| Metric | Meaning |
|---|---|
| WER | Word error rate = (substitutions + deletions + insertions) / reference words |
| CER | Character error rate (the useful measure for Tamil, Hindi and other Indian scripts) |
| sub / del / ins | Wrong words / missed words / words that were never said |
| LID% | Spoken-language identification accuracy (when the engine reports a language) |
| s/clip, RTF | Processing time per clip; real-time factor = processing time / audio length (lower is faster) |
| stream WER | `stream_sim.py`: WER when a continuous stream is cut into utterances by the app itself |

Scoring normalisation (same for every engine): Unicode NFC, lower case, punctuation removed; English filler
words (uh, um…) ignored; English numbers compared as digits ("seventeen" = "17", "4.5%" = "four point five
percent"), so number *formatting* is not counted as a recognition error.

## Test sets

`python benchmarks\fetch_public.py` downloads small sets of **real human speech** from public research corpora
(about 60 MB). `make_synthetic_tech.ps1` creates a **synthetic** set with Windows text-to-speech.

| Set | Category | Source | Notes |
|---|---|---|---|
| ami_ihm | English business meetings | AMI meeting corpus, headset mics | real meetings, overlapping and disfluent speech |
| ami_sdm | Noisy / far-field meetings | AMI, single distant mic | like a webcam / room mic |
| earnings22 | English business / finance | Earnings-22 calls | numbers, company names |
| edacc_indian | Indian-accented English | EdAcc, speakers with Indian L1 | conversational |
| mile_tamil | Tamil | IISc MILE Tamil | read speech |
| mucs_hindi | Hindi | MUCS 2021 Hindi | read speech |
| switch_ta_en | Language switching | MILE Tamil clip + AMI English clip | real speech, constructed switch |
| synthetic_tech | Technical vocabulary | Windows TTS | **synthetic**: tests custom words and false insertions only |

These are public research recordings, not your meetings. **Results on your own meetings are pending until
you add recordings** (below).

## Pending categories – add your own recordings

Create a folder per category under `benchmarks\data\` (for example `my_english_meetings`) containing WAV
files and a `manifest.jsonl` with one line per file:

```json
{"audio": "standup_01.wav", "reference": "the exact words that were said", "language": "en", "category": "english_business_meeting"}
```

* `language`: `en`, `ta`, `hi`, ... or `ta+en` for mixed / switching.
* `reference`: type what was actually said, word for word (keep the language and script that was spoken;
  Tamil in Tamil script, English words in English).
* Clips of 3–30 seconds work best; a whole meeting can be cut into such clips.

Categories still needing real recordings: English business meetings, English technical discussions,
Tamil, Tamil–English mixed conversations, other Indian languages, multiple speakers, language switching,
noisy and low-volume audio.

## Running

```powershell
# one set, one engine
backend\.venv\Scripts\python.exe benchmarks\run_benchmark.py --set ami_ihm --engine app --app-language auto
backend\.venv\Scripts\python.exe benchmarks\run_benchmark.py --manifest benchmarks\data\my_english_meetings\manifest.jsonl --engine app

# engines: app (the application's own path), kili, indic:<lang>, whisper:<size> [--lang auto]

# the whole suite against a version of the code (e.g. a git worktree of an older version)
powershell -File benchmarks\run_suite.ps1 -Label improved
powershell -File benchmarks\run_suite.ps1 -Label original -Backend C:\path\to\old\backend -Engines

# continuous stream through the app's own segmentation (quiet speakers: --quiet 0.1)
backend\.venv\Scripts\python.exe benchmarks\stream_sim.py --set ami_ihm --clips 25 --label improved

# custom vocabulary: term recall and false insertions
backend\.venv\Scripts\python.exe benchmarks\hotword_eval.py synthetic_tech ami_ihm earnings22

# language identification accuracy (full clips and first 2 s)
backend\.venv\Scripts\python.exe benchmarks\lid_eval.py --models small --langs en,ta,hi

# tables
backend\.venv\Scripts\python.exe benchmarks\summarize.py
```

Results are written to `benchmarks\results\*.json` (per-clip reference, hypothesis and error counts).
