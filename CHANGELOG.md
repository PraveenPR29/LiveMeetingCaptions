# Changelog

All accuracy numbers are from the benchmark in `benchmarks/` (public research recordings unless stated);
real-meeting accuracy remains to be measured with your own recordings.

## 1.3.1 – stability release

* **Wrong-language warning.** When 3 of the last 4 English/Tamil-model lines have low model confidence (average
  token log-probability below −0.35), the app shows one warning per meeting: add the language in
  Settings › Meeting languages. Those lines are marked "⚠ language?". Caption text is never changed.
  Measured: Hindi through the English/Tamil model – 100% of lines marked, warning fired; real English and Tamil
  (205 clips: AMI, Earnings-22, EdAcc, MILE, switching set) – 0.5% of lines marked (1 clip), warning never fired.
* Fixes in that feature before release: a line that grows into a longer sentence is re-checked as a whole;
  the warning counter starts fresh for every meeting.
* Test audio pack builder (`benchmarks/make_test_pack.py`).
* 81 automated tests.

## 1.3.0 – audio sources

* Optional app-only meeting audio (Windows process loopback): only Teams / Zoom / browsers, no other desktop sound.
* Echo / duplicate detection (mic hearing the loudspeakers): duplicates dropped, own speech kept and marked.
* "My voice" enrolment: microphone lines labelled "You" / "Nearby voice" (label, hide or off); overlap marking.
* Audio check (6 scenarios) and optional "Save meeting audio" per source.
* Optional GTCRN microphone enhancement (off by default: helped only with a nearby talker).

## 1.2.0 – second pass

* Optional second-pass check of uncertain English words (off by default: no clear gain measured).
* Word-level confidence; meeting-topic context; per-line caption display time (latency).
* Competitor comparison framework (`compare_apps.py`, `docs/COMPETITIVE_BENCHMARK.md`).

## 1.1.0 – accuracy review

* Silero VAD segmentation per source (quiet speakers no longer dropped), whole-sentence caption lines,
  per-source language state, model routing without silent fallback, per-engine filters.
* IndicConformer reference front end (Hindi CER 2.9% → 2.0%, Tamil 6.8% → 5.2%).
* Custom vocabulary for Parakeet (term recall 32/40 → 39/40 on synthetic tests, 0 false insertions).
* Numbers as digits; meeting-languages setting; backlog handling.
* Stream test, identical audio: WER 13.11% → 8.33%.

## 1.0.0 – first release

* Live captions (Parakeet Kili for Tamil + English, IndicConformer for Indian languages, Whisper for others),
  subtitle bar, speaker names, AI summaries, history and search, exports, offline installer.
