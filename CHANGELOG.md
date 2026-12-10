# Changelog

All accuracy numbers are from the benchmark in `benchmarks/` (public research recordings unless stated);
real-meeting accuracy remains to be measured with your own recordings.

## Unreleased – Phase A: speech after digital silence

* **The start of a sentence after true digital silence is no longer missed** (finding F2 of
  `docs/AUDIO_PIPELINE_DIAGNOSIS_2026-12-10.md`). Exact digital silence (all samples zero) is now given to the speech
  detector instead of being skipped, so it no longer keeps the memory of the previous sentence. Near-silent audio
  is handled exactly as before. `audio_capture.py` only; switch: `SourceStream.vad_silence_feed`.
  * 10 Dec benchmark track 01 (synthetic voices, silent gaps), full pipeline: WER 24.1% → 7.8%, deleted words 32 → 3.
  * Stream benchmark, normal level, compared with 1.4.1: unchanged on AMI, EdAcc, MILE Tamil, Tamil-English and Hindi;
    Earnings-22 9.62% → 9.19%.
  * With quiet speakers, mean of 5 stream orders: Tamil-English 11.67% → 10.75%, Earnings-22 9.32% → 8.89%,
    AMI 19.59% → 20.06%. One AMI order is worse by +2.05: a quiet speaker merged into a loud speaker's utterance.
    That weakness already existed (finding F5).
  * Not yet measured on a real Teams / Meet / Zoom recording: the next test with Save audio on will show how much
    digital silence real meeting audio contains.

## 1.4.1 – UI fix

* **Window controls no longer disappear in a narrow window.** The custom title bar needed ~470 px but the window
  can be 340 px wide, so Minimize / Maximize / Close were pushed off the right edge. The controls now never shrink;
  below 520 px the "Subtitles" button shows only its icon, and below 400 px the "Live Captions" name is hidden
  (the logo stays). Verified at 340–1920 px wide, restored and maximized (`app/ui/style.css` only).

## 1.4.0 – Phase 2: audio pipeline (approved P1–P5)

* **P1 Device choice:** Settings › Audio sources › Microphone and "Meeting sound plays on" (default: Windows default).
  A chosen device that is not connected falls back to the default with a warning. The Live tab shows the devices
  in use with their native format.
* **P2 Compare microphones:** all microphones record at the same time ("I speak" / "Someone near me speaks"); per mic
  speech level, background, SNR, clipping, recognised text, and "you vs nearby" isolation in dB; recommends a mic
  and can switch to it.
* **P3 Dropped audio is no longer hidden:** Windows capture overflows are counted per source, warned once, saved with
  the meeting (`source_stats.dropouts_*`); capture buffer 32 ms → 500 ms (reading stays in 32 ms blocks).
  Measured on this PC: 0 dropouts with either buffer, idle and under full speech-model load.
* **P4 Audio check report:** device names, native sample rate / channels, dropouts, fallback warnings, what was
  recognised from each source; devices that send pure digital silence are reported as "no signal".
* **P5 Processed audio:** with "Save meeting audio", also `<meeting>_<source>_processed.wav` (exactly what the
  speech model received, after levelling / enhancement) and `<meeting>_processed_index.json` (offsets → meeting times).
* 94 automated tests. Recognition unchanged (AMI stream 16.72%, Tamil stream 5.87%, identical to 1.3.1).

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
