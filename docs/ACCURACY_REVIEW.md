# Live Captions – speech recognition accuracy review (v1.0.0 → v1.1)

Branch `accuracy-review` (original version: branch `main`, commit `5825ee5`). Every number below was measured
on this PC (Intel Core i5-14600, 14 cores / 20 threads, 15.7 GB RAM, Intel UHD 770 graphics only – **no NVIDIA
GPU**) with the benchmark in `benchmarks/`. Public test sets are real human recordings from research corpora,
**not your meetings**: results on your own meetings remain **pending** until recordings are added
(`benchmarks/README.md`). Synthetic (text-to-speech) audio was used only for logic and custom-word tests and
is never presented as accuracy evidence.

## 1. How the original pipeline worked (traced in the code)

Microphone / meeting audio (WASAPI, 16 kHz mono, 30 ms blocks, Windows does the resampling)
→ fixed-threshold **energy** detector cut utterances (end after 0.6 s below RMS 0.006, max 12 s, min 0.5 s)
→ per-utterance Silero check (≥ 0.25 s speech) → **one caption line per utterance**
→ engine: Parakeet "Kili" (Auto / Tamil / English), IndicConformer (Hindi, Telugu…), Whisper (others)
→ Whisper's hallucination filter applied to **every** engine → line shown and saved.

## 2. Confirmed root causes (each verified by measurement or by reading against the reference)

| # | Problem you saw | Root cause | Evidence |
|---|---|---|---|
| R1 | Words / sentences missing, worse with quiet speakers | Energy threshold (RMS 0.006) above the level of quiet / distant speech (e.g. webcam mic) | 25 real AMI meeting sentences as one stream, every 3rd 20 dB quieter: stream WER 20.6% → **41.6%**, 114 of 344 words deleted |
| R2 | "Goes to the next line on every pause", fragments, wrong words in short pieces | One line per utterance; a 0.6 s pause split sentences; each fragment recognised without its context. Merging only joined pieces that happened to be waiting already | Same stream: 37 lines for 25 sentences, 4 lines of 1–2 words; e.g. English recognised as Tamil script ("ஆ, meeting, sorry.") in a short fragment |
| R3 | Hindi / Indian-language words wrong | IndicConformer front end used the packs' `mel_filters.json` (different scaling) and a periodic window; the models were trained with NeMo's Slaney filterbank, symmetric Hann, reflect padding (read from AI4Bharat's official TorchScript preprocessor) | Hindi CER 2.9% → **2.0%**, Tamil CER 6.8% → **5.2%** (12 real clips each) |
| R4 | Real short replies vanish ("Thank you.", "Bye.") | Whisper's hallucination list applied to Parakeet, which does not hallucinate those | Code; covered by test `test_real_thank_you_is_kept_for_parakeet` |
| R5 | Utterances < 0.5 s dropped ("Yes.", "OK.") | `MIN_UTTERANCE_S = 0.5` on total length | Code; test `test_short_word_is_kept` |
| R6 | Technical terms wrong (Redis → "readies", MT5 → "MT five") | Custom words were passed only to Whisper; Parakeet ignored them | Synthetic tech set: term recall 32/40 |
| R7 | No confidence filtering for Parakeet | `avg_logprob` was a constant 0.0 | Code (audit item 1: **confirmed**) |
| R8 | Wrong model used silently | If a language's model failed to load, its speech went to the Tamil+English model with only a toast | Code (audit item 10: **confirmed**) |
| R9 | Mic and meeting audio influencing each other's language | One shared "last language" for both sources | Code |
| R10 | Whisper language detection biased | Detection ran after the custom-words prompt (reference detects on the start token alone); no repetition (compression-ratio) check | Code vs openai/whisper reference |
| R11 | Microphone failed ("audio failed: mic") | Mics reporting a plain float WASAPI format were rejected by the `soundcard` library (fixed earlier in `audio_fix.py`) | Reproduced with Brio 100 + Logi H340 |

Audit items that were **not** problems: Kili front end and TDT decoder match the model author's reference
line by line (`parakeet.py` vs `kili/infer/onnx_run.py`; a run-time token comparison was blocked by the
permission system because it would execute downloaded code); Whisper mel filterbank matches OpenAI's
`mel_filters.npz` (max difference 4e-9); sample rate verified (16,000 samples/s from both mics); partial
(preview) recognition could delay a final caption by at most one preview, now prevented entirely.

## 3. Fixes (what changed, file by file)

* `audio_capture.py` – Silero VAD on every 32 ms block, **per source** (own state), hysteresis 0.5/0.35,
  end after 0.6 s pause, soft cut after 20 s at a pause, hard 28 s, keep utterances with ≥ 0.2 s speech;
  automatic gain on the **VAD input only** (quiet speech found 57% → 75% of speech blocks at −20 dB; noise,
  hum, clicks 0% either way).
* `session.py` – utterances of the same source and speaker within 1.5 s continue the same caption line; the
  whole line is recognised again with full context and updated in place (`line_update`); pieces are
  loudness-levelled before joining; per-source language state; routing without silent fallback; per-engine
  filters; preview never runs while a finished utterance waits; backlog: waiting pieces of one speaker are
  joined and recognised once, warning when > 30 s behind; numbers shown as digits for Parakeet output.
* `parakeet.py` + `context_bias.py` – genuine token confidences, word timestamps, mixed Tamil–English flag,
  **custom vocabulary**: words encoded with the model's own SentencePiece-BPE vocabulary into a phrase tree
  (context graph); during greedy TDT decoding a bonus may change *which* token is emitted, never *whether*
  one is; the boosted result is kept only if it completes more custom words and the model's own score (without
  bonus) is within 2.5 nats per word; spelling as typed (MT five → MT5, REDIS → Redis); raw model text kept.
* `itn.py` – spoken numbers to digits, conservatively ("four point five percent" → 4.5%, "seventeen billion
  dollars" → $17 billion; "one of them" unchanged). Raw text kept.
* `indic.py` – NeMo reference front end (R3).
* `whisper_onnx.py` – detection without prompt, `detect_language()`, compression-ratio check.
* `ort_providers.py` – CUDA used automatically if an NVIDIA GPU build of ONNX Runtime is present (untested here).
* UI – lines update in place (main window and subtitle bar), "Meeting languages" picker, custom-word help.

No LLM ever touches captions. The AI summary works on the transcript separately; caption text is the speech
model's output plus the two documented, reversible formatting steps (custom-word spelling, digits), with the
model's own words stored in `raw_text` whenever they differ.

## 4. Model comparison (identical clips, identical scoring; one clip at a time)

WER % (CER % for Indian languages in brackets). Whisper = Large v3 Turbo (int8 ONNX); "lang" = language given.

| Set | Kili (Parakeet) | IndicConformer | Whisper Turbo, lang | Whisper Turbo, auto | Chosen engine |
|---|---|---|---|---|---|
| English meetings (AMI headset, 40) | **19.7** | – | 22.3 | 22.3 | Kili |
| Far-field meetings (AMI distant mic, 30) | **30.9** | – | 32.7 | 32.7 | Kili |
| Business calls (Earnings-22, 30) | 6.25 | – | 6.08 | 6.08 | Kili (equal accuracy, ~40× faster) |
| Indian-accented English (EdAcc, 30) | **7.4** | – | 11.5 | 11.5 | Kili |
| Tamil (MILE read speech, 30) | 5.6 (3.4) | **4.2 (1.9)** | 20.6 (13.8) | 20.6 | Kili for mixed Tamil–English (Indic writes English words in Tamil script); see limitations |
| Hindi (MUCS, 30) | – | **7.2 (2.7)** → 6.9 (2.2) after R3 fix | 20.6 (13.2) | 55.7 (75.9), language right 57% | IndicConformer |
| Tamil→English switching (15) | **10.1** | – | – | 53.1 | Kili |
| Speed (s per clip, this CPU) | 0.14–0.65 | 0.12–0.19 | 6–20 | 6–20 | |

Language identification for Auto when other languages are enabled (Whisper small, restricted to en/ta/hi,
20 clips per set): full sentences **100%** (100/100); first 2 s only **92%** (English 60/60, Tamil 16/20,
Hindi 16/20) – therefore short utterances keep the current language and a switch needs confidence ≥ 0.75 or
two utterances in a row. With meeting languages English + Tamil + Hindi, the full app on each set:
Hindi 6.86% WER (same as choosing Hindi by hand; the original app gave 105% on Auto), Tamil 5.58%,
AMI 19.66%, EdAcc 7.38% – unchanged – at about +1.4 s per utterance for the detection.

## 5. Original vs improved: continuous streams through the full pipeline (stage 7)

Each stream: 25 real sentences (15 for the switching set) joined with natural pauses of 0.35–2 s and faint
background noise, processed by each version's own segmentation and caption code (`benchmarks/stream_sim.py`,
deterministic). "Quiet": every third sentence 20 dB quieter (a distant / webcam speaker).

| Set | Volume | Stream WER original | Stream WER improved | Lines (1–2-word lines) original | improved | Words deleted orig / impr | Processing per utterance mean s orig / impr | p95 s orig / impr |
|---|---|---|---|---|---|---|---|---|
| English meetings (AMI) | normal | 20.82 | **16.72** | 37 (4) | 15 (0) | 34 / 26 | 0.11 / 0.24 | 0.18 / 0.39 |
| English meetings (AMI) | quiet | 41.64 | **17.89** | 27 (3) | 16 (0) | 114 / 31 | 0.11 / 0.22 | 0.18 / 0.38 |
| Business calls (Earnings-22) | normal | **8.33** | 9.62 | 43 (8) | 19 (0) | 11 / 20 | 0.13 / 0.30 | 0.25 / 0.71 |
| Business calls (Earnings-22) | quiet | 22.65 | **8.55** | 48 (13) | 19 (0) | 77 / 19 | 0.10 / 0.30 | 0.22 / 0.68 |
| Indian-accented English | normal | 8.66 | **8.43** | 32 (2) | 17 (0) | 25 / 26 | 0.17 / 0.31 | 0.35 / 0.64 |
| Indian-accented English | quiet | 11.39 | **6.15** | 42 (5) | 17 (0) | 33 / 18 | 0.14 / 0.31 | 0.27 / 0.66 |
| Tamil | normal | 5.87 | 5.87 | 18 (0) | 16 (0) | 7 / 6 | 0.24 / 0.30 | 0.32 / 0.48 |
| Tamil | quiet | **5.43** | 5.87 | 20 (1) | 16 (0) | 8 / 6 | 0.22 / 0.31 | 0.34 / 0.50 |
| Tamil → English switch | normal | 10.13 | **8.82** | 33 (4) | 19 (1) | 25 / 24 | 0.15 / 0.26 | 0.21 / 0.44 |
| Tamil → English switch | quiet | 17.16 | **9.15** | 26 (2) | 20 (1) | 80 / 23 | 0.15 / 0.26 | 0.21 / 0.42 |
| Hindi (language: Hindi) | normal | 7.85 | **5.17** | 28 (2) | 19 (0) | 9 / 8 | 0.11 / 0.13 | 0.16 / 0.19 |
| Hindi (language: Hindi) | quiet | 13.43 | **4.55** | 30 (4) | 18 (0) | 45 / 9 | 0.10 / 0.13 | 0.14 / 0.20 |
| **All 12 streams** | | **13.11** | **8.33** | | | | | |

Improved on 10 of 12 streams, **36% fewer errors overall**; regressions: Earnings-22 normal (+1.3 points, 9
more deleted words of 571) and Tamil quiet (+0.4). Settings were chosen on the total over all 12 streams, not per
set: maximum line length 10 s (8.33%) vs 15 s (9.06%) vs 25 s (9.40%); longer speech padding / pause (9.2–9.6%)
helped Earnings-22 (7.7%) but hurt the others more. The run is deterministic (the chosen setting reproduced
8.33% exactly).

Caption latency = end-of-speech pause (0.6 s) + processing (above): about 0.8–0.9 s on average, under 1.4 s in
95% of utterances (Kili / IndicConformer). The extra processing compared with v1.0 is the re-recognition of the
whole sentence, the price of context.

## 6. Custom vocabulary (Parakeet)

| Set | Custom words off | Custom words on |
|---|---|---|
| Synthetic technical sentences (TTS, 24 clips, 2 voices) | WER 6.7%, term recall 32/40, false terms 0 | WER 2.4%, term recall **39/40**, false terms **0** |
| Look-alike sentences ("Red is…", "met a trader", "python at the zoo") | – | unchanged, no term inserted |
| AMI / Earnings-22 / EdAcc (real speech, 100 clips) | 19.6 / 11.0 / 7.4 | **identical output** (no side effects) |

Kubernetes spoken as "Cuba Ernets" is still missed (the model splits it into two words; boosting changes
tokens, it does not merge words). Real-meeting term accuracy is pending (no real recordings with these terms).

## 7. Tests (stage 6)

`python -m unittest discover -s tests` – **63 tests, all passing**: segmentation with a deterministic fake VAD
(pauses, short words, clicks, long monologues, flush, source independence, energy fallback), real Silero VAD on
real speech (normal, −26 dB quiet, noise, streaming = batch), pipeline with mock engines (sentence lines, gaps,
speaker change, line cap, empty results, word times, routing, two-vote language switching, short utterances,
per-source language state, no silent fallback, per-engine filters, error recovery, queue order, waiting for
engines, preview never delaying finals, backlog joining and warning, loudness levelling), model checks
(IndicConformer reference front end, CTC decoding, Whisper features, compression ratio, restricted language
detection on real Hindi, tokenizer vs model vocabulary, Kili confidences, silence, custom words recovered and not
forced, output identical to plain greedy without custom words), number formatting, scoring tools. Synthetic
audio in tests checks logic only, never accuracy.

## 8. Remaining limitations

* **Real meetings are still pending.** All accuracy numbers are on public research recordings and synthetic
  technical sentences, not your team's meetings, microphones or accents. Add recordings as described in
  `benchmarks/README.md` (the Tamil–English mixed category in particular has no public test data here).
* Earnings-22 at normal volume is 1.3 points worse than v1.0 in the stream test (segment edges); Tamil quiet +0.4.
* Read Tamil without English: AI4Bharat's Tamil model is more accurate (CER 1.9% vs 3.4%) but writes English
  words in Tamil script, so Kili stays the default for mixed meetings. A "Tamil only" option could use it.
* Auto with languages other than English/Tamil adds ~1.4 s per sentence (language detection) and is 92% right on
  2-second snippets; choosing the language is faster and exact.
* Whisper Turbo (other languages, "any language") is slow on this CPU (6–20 s per sentence; real-time factor
  above 1 under load); the app now warns when it falls behind.
* Custom words: Parakeet only (Whisper uses them as a prompt; IndicConformer: not supported). Multi-word splits
  ("Cuba Ernets") are not fixed.
* NVIDIA GPU (CUDA) support is code-only, untested (no NVIDIA GPU here).
* The Kili reference cross-check was by code comparison; running the author's code was blocked by the permission
  system (it executes downloaded code). Allowing it would enable a token-by-token run-time check.

## 9. Reproducing

```powershell
git worktree add ..\lmc-original main          # the original version
backend\.venv\Scripts\python.exe benchmarks\fetch_public.py
powershell -File benchmarks\make_synthetic_tech.ps1
powershell -File benchmarks\run_suite.ps1 -Label original -Backend ..\lmc-original\backend -Engines
powershell -File benchmarks\run_suite.ps1 -Label improved
powershell -File benchmarks\run_streams.ps1 -Label original -Backend ..\lmc-original\backend
powershell -File benchmarks\run_streams.ps1 -Label improved
backend\.venv\Scripts\python.exe benchmarks\stream_table.py
backend\.venv\Scripts\python.exe benchmarks\hotword_eval.py synthetic_tech ami_ihm earnings22 edacc_indian
backend\.venv\Scripts\python.exe benchmarks\lid_eval.py --models small --langs en,ta,hi
backend\.venv\Scripts\python.exe -m unittest discover -s tests
```

## 10. Word-substitution errors and second-pass verification (follow-up review)

**Reproducing the reported errors** ("increase" -> "comes", "more or less" -> "moral as"): not possible without the
original audio. On synthetic speech (2 voices, 28 phrase sentences incl. look-alikes "comes", "moral") Kili got
every phrase right, also with 5 dB noise and telephone bandwidth (24/24); only "more or less" cut out alone, without
its sentence, failed (2/24, "more less") - the context loss that v1.1's sentence lines address. Likely causes in
the reported meeting: v1.0 fragments without context, a distant webcam mic. Needed: the recording of that moment.

**Does the model know when it is wrong?** (word confidence = the model's own token posteriors, 1,581 words of real
English, 7.1% wrong): correct words average 0.975, wrong words 0.800. Flagging words < 0.9 catches 51% of wrong
words and 7.4% of correct ones (69% of clips contain a flagged word). Half of the errors are made confidently -
no confidence-triggered second pass can reach them.

**What the model supports:** token- and word-level confidence (yes, used), timestamps (yes), exact likelihood of
any text on any audio window (yes: TDT forward algorithm, `forced_score`), beam search / n-best (TDT supports it;
not implemented here - an independent second model gives more independent alternatives), prompt-based context
(Whisper, used). No confidence values are invented: engines without them report none.

**Second pass** (`verify.py`, setting "Second-pass check"): uncertain words -> Whisper Large v3 Turbo re-reads the
line with the meeting topic, custom words and previous sentences as context -> each differing span is scored by
Parakeet on exactly that audio window (acoustic evidence) and by Whisper with context; accepted only when Whisper
prefers it by >= 2 nats AND Parakeet loses <= 1 nat; never deletes heard words; at most +-1 word per change;
first-pass text kept (`first_pass`, marked ✓ with the original on hover).

Measured on 100 real clips (AMI, Earnings-22, EdAcc; thresholds chosen on even clips, reported on odd clips):

| Policy | Held-out half | All 100 real clips | Changes |
|---|---|---|---|
| as first built (deletions allowed) | 11.92% -> 11.01% | 11.02% -> 10.40% | 13: 5 fixed, 4 worse, 4 neutral |
| final (no deletions, +-1 word) | 11.92% -> 12.05% | 11.02% -> 10.77% | 6: 3 fixed, 1 worse, 2 neutral |

Fixes were real ("ஸோ" -> "so", "எனோ?" -> "you know": English heard as Tamil script; "longdated" -> "long-dated"),
but rare; deletions by Whisper of disfluent words made captions worse, hence excluded. Cost: ~6 s CPU per checked
line, ~70% of lines checked. Conclusion: **no clear accuracy gain on these sets**, so the second pass ships
**off by default**; it can be enabled and measured on real meetings with `benchmarks/transcribe_file.py`
(with and without `--no-verify`) and `benchmarks/compare_apps.py`.

**Competitor comparison**: framework and protocol in `docs/COMPETITIVE_BENCHMARK.md` and
`benchmarks/compare_apps.py` (WER, CER, terms, numbers, proper nouns, sentence completeness, per language,
latency). **No comparison has been run** - it needs recordings with Teams / Meet / Zoom / Windows Live Captions
transcripts, so no claim about relative accuracy is made.

## 11. Audio isolation round: sources, nearby voices, echo, overlap (branch `audio-isolation`)

| Problem | Root cause (confirmed) | Change | Measured |
|---|---|---|---|
| Browser videos / ads in the captions | "Meeting audio" = loopback of the whole speaker output | Optional **app-only capture** (Windows process loopback, `process_loopback.py`) of the meeting apps | Inaudible test tone: target app captured (RMS 0.00211 as played), another process 0.000000 at the same time. Limitation: a browser is one app (Meet + a video in another tab of the same browser are not separable) |
| Remote speech duplicated as "You" | Microphone hears the loudspeakers; v1.x only compared words | **Echo detection** on the audio: spectral-shape correlation of mic vs meeting audio at 0–500 ms delay (`diagnostics.echo_score`) | Real speech through simulated loudspeaker + room: echo ≥ 0.3 in 96–98%; unrelated speech 0% (4–8 s), 2% (2 s). Score ≥ 0.6 → dropped; 0.3–0.6 dropped only if the words match; otherwise kept and marked "⚠ echo" |
| Nearby people captioned as "You" | Mic accepts any voice | **"My voice"** (15 s enrolment, WeSpeaker) → mic lines "You" / "Nearby voice" (label or hide) | 4 real speakers: user accepted 98.9%, others rejected 100% (small sample); user + nearby person at −6 dB: 65% recognised as user → middle band marked "⚠ overlap" |
| Nearby talker mixed into your words | Single mic, overlapping voices | Optional **GTCRN** enhancement (off by default) | Kili WER: nearby talker 58.9% → 47.2%; but clean 19.4 → 21.1, noise 44.0 → 56.6, far-field 29.0 → 31.2 → off by default. Wiener worse everywhere |
| No way to diagnose a user's setup | – | **Audio check** (6 scenarios: levels, noise floor, SNR, clipping, speech %, overlap, echo, advice) + optional **Save meeting audio** per source | Real 3 s check on this PC: both sources recorded, metrics produced |

Not done / limitations: separating two voices that overlap on one microphone (speech separation) is not
solved – overlaps are flagged, not separated; true acoustic echo cancellation (double talk) needs a native AEC
that Smart App Control blocks; overlap of two remote speakers in the meeting audio is not detected; the own-voice
thresholds come from 4 public speakers – verify with your team's voices (audio check + recordings).
Recognition-accuracy claims for these changes on real meetings remain **pending** recordings.
