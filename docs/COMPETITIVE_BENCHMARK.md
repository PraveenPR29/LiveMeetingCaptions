# Comparing Live Captions with other caption apps

Goal: measure – not assume – how Live Captions compares with Google Meet, Microsoft Teams, Zoom and Windows Live
Captions on **the same speech**, scored the same way against a **manually corrected reference transcript**.
No comparison result exists until this procedure has been run; this document and `benchmarks/compare_apps.py`
are the framework. (Those services cannot be run from here: they need accounts, live meetings and, for Meet,
Teams and Zoom, their cloud services.)

## 1. Record the test material once

Use real meetings or a scripted session that covers the cases you care about:

| Category | Example content |
|---|---|
| English business | status updates, decisions, action items |
| English technical | MT5, MetaTrader, PostgreSQL, Redis, WebSocket, Kubernetes, API |
| Trading vocabulary | leverage, margin requirement, liquidity, commission, deposit and withdrawal, trading account |
| Numbers | prices, percentages, account numbers, dates ("4.5%", "1:500", "25,000") |
| Proper nouns | people and company names |
| Phrases | more or less, increase and decrease, in case of, as a result, at the same time |
| Tamil, Tamil–English mixed, Hindi | normal speech in each, and switching within the meeting |
| Conditions | headset mic, laptop/webcam mic, noisy room, quiet speaker, two people talking |

Record the meeting audio (e.g. Windows Voice Recorder, OBS, or the meeting's own recording) as WAV or MP3
→ convert to WAV. Note the microphone(s), room and network.

## 2. Get every app's captions for the same speech

Best: **play the same recording to each app** (a second PC/phone plays it into the meeting or the PC's audio),
so every app hears identical audio. Otherwise, run the apps **at the same time in one live meeting**.

| App | How to get the transcript |
|---|---|
| Live Captions (this app) | Live: History → the meeting → Export JSON (contains caption display times). From a file: `backend\.venv\Scripts\python.exe benchmarks\transcribe_file.py recording.wav live_captions.json --custom-words "..." --topic "..."` |
| Microsoft Teams | Turn on transcription; after the meeting download the transcript (.vtt or .docx) |
| Zoom | Cloud recording with audio transcript → download the .vtt; or save captions from the meeting |
| Google Meet | Turn on transcripts (Workspace) → Google Doc in Drive → download .docx / .txt |
| Windows Live Captions | Has no export: screen-record while it runs and type what it displayed, or copy what is visible into a .txt. Mark it "manual capture" |

Write down the **version and settings** of every app (language, captions language, custom vocabulary if any).

## 3. Make the reference transcript

Start from any transcript (e.g. this app's export), then **listen and correct every word** to what was actually
said. One sentence per line in `reference.txt`. Mark the language of lines that are not the main language:
`[ta] ...`. Keep Tamil in Tamil script and English words in English.

## 4. Put it together and score

```
benchmarks/comparisons/2026-12-standup/
  recording.wav
  reference.txt
  live_captions.json
  teams.vtt
  zoom.vtt
  meet.docx
  windows_live_captions.txt
  comparison.json
```

`comparison.json`:

```json
{
  "recording": "2026-12-standup (12 min, 4 speakers)",
  "language": "en",
  "conditions": "office, headset + one laptop mic, 2 speakers with Indian English accent, no background noise",
  "terms": ["MT5", "MetaTrader", "PostgreSQL", "Redis", "margin", "leverage", "deposit", "withdrawal"],
  "proper_nouns": ["Ravi", "Finnovic"],
  "apps": {
    "Live Captions": {"file": "live_captions.json", "version": "1.1.x", "settings": "Auto (English+Tamil), custom words on, second pass on"},
    "Microsoft Teams": {"file": "teams.vtt", "version": "Teams (date)", "settings": "spoken language English"},
    "Zoom": {"file": "zoom.vtt", "version": "Zoom 6.x", "settings": "..."},
    "Google Meet": {"file": "meet.docx", "version": "Meet (date)", "settings": "..."},
    "Windows Live Captions": {"file": "windows_live_captions.txt", "version": "Windows 11 24H2", "settings": "manual capture", "latency_note": "not measurable without screen recording"}
  }
}
```

Run: `backend\.venv\Scripts\python.exe benchmarks\compare_apps.py benchmarks\comparisons\2026-12-standup`
→ table on screen + `results.json`.

## 5. What is measured

| Metric | Definition |
|---|---|
| WER / CER | word / character error rate vs the reference (same normalisation for all apps; number formatting not counted) |
| Technical terms | share of the listed terms in the reference that the app got exactly right |
| Numbers | share of numbers in the reference recognised correctly |
| Proper nouns | share of listed names (and capitalised words inside sentences) recognised correctly |
| Sentence completeness | share of reference sentences with at least 90% of their words recognised |
| Per language | share of words not recognised per language tag |
| Caption latency | this app: measured per line (shown time − end of speech). Others: only from a screen recording (time between end of speech and caption appearing), otherwise reported as "not measured" |

Fairness rules: identical audio; every app on its best documented settings for that language; reference made
independently of any single app's output (corrected by listening); report all categories, including those where
this app is worse; one recording is anecdotal – use several (at least 30 minutes in total per category).
