# Real-world meeting transcript quality audit: meeting of 11 Dec 2026, 17:06 (33 min 46 s)

Investigation only: **no application source file was changed.** The analysis script is in
[meeting-audit-2026-12-11/analyse_transcript.py](meeting-audit-2026-12-11/analyse_transcript.py).
The meeting transcript itself is not stored in the project, because it is private meeting content.

## 0. Evidence available, and its limits

| Evidence | Available? | Consequence |
|---|---|---|
| Exported TXT transcript (132 lines) | Yes | Counts, duplicates, ordering, gaps and labels can be measured. |
| Saved meeting file (`transcripts\20261211-17xxxx.json`) | **No.** The meeting was not recorded on this PC: the newest file here is 14:27 today. | No confidence values, word times, "language?" marks, echo scores, device names, dropout counts or settings for this meeting. |
| Original audio (Save audio) | **No.** Save audio is off by default. | **No WER, CER, missed-speech, speaker-accuracy or latency figure can be calculated for this meeting.** Every audio-level cause below is marked *to be tested*. |

How labels map to sources, verified in [session.py:742-753](../backend/session.py#L742-L753): **"You" = every microphone line**, because no "My voice" profile is used. **"Speaker N" = meeting (system) audio** with speaker tracking. So "You" here means "the microphone heard it", not "the user said it".

## 1. Observed problems (measured on the transcript)

| # | Problem | Measurement | Examples |
|---|---|---|---|
| P1 | Same speech captioned twice, from mic and meeting audio | **7 confirmed pairs** (word overlap ≥ 60%, ≤ 10 s apart); one more probable (06:29). That is 7 of the 23 content mic lines during the call (30%). | 03:39 You "And we are still stuck on it." / 03:38 Speaker 2 "And we are still stuck on this."; 07:39 identical sentence under both labels. |
| P2 | One-word / filler captions | **42 of 132 lines (32%)**: You 24, Speaker 2 8, Speaker 3 10 | "ம்.", "உம்.", "ஹம்.", "Yeah.", "ok." |
| P3 | Long periods without meaningful text | From 11:54 to the end (22 min), meeting audio produced only 3 lines, all fillers. 7 gaps ≥ 60 s; the longest is 153 s. | 11:54 → 14:25 → 16:33 → 18:55 contain only "ம்", "No", "உம்", "ஆ". |
| P4 | Room speech captioned as "You" after the call | 29 of the 32 lines after 11:54 are mic lines; 19 of them are fillers. | 25:15–31:27 Tamil/English work conversation, some garbled ("இது ஆறு எரிசிவிட்டானதாக பாஸ் தொடர்ச்சாவத்தை."). |
| P5 | Timestamps out of order | **3 inversions**: 01:11 → 01:10, 01:51 → 01:50, 03:39 → 03:38. Each one is a mic line and a meeting-audio line finishing at the same moment. | |
| P6 | Probable second speaker label for the same person | Speaker 3 has 12 lines; 10 are fillers. Its only long line (01:26 "Now this is the group… Copy the group name.") has the same instructing role as Speaker 2. | *Unverified:* needs the audio. |
| P7 | Truncated sentences | At least 6 lines end mid-phrase. | "The one you was", "Only the value, not the", "your friendship with him should be outside the work area, not the" + next line "not inside the work promises." |
| P8 | Suspected misrecognitions (no audio to confirm) | — | "Ain dollar is more collecting", "Like they're doing urchin", "A lead tem B there is no tem equals to", "elite MB is on vivo percentage hundred", "MPFY" / "empty five", "PL standard new stages", "work promises" (premises?), "Now you can disappear" (disable?). |

Script split of the 90 non-filler lines: You 23 Latin / 10 mixed / 3 Tamil; Speaker 2 49 Latin / 2 mixed / 1 Tamil; Speaker 3 2 Latin.

## 2. Pipeline trace (actual code, version 1.4.2)

| Stage | Code | What it does | Relevance to this meeting |
|---|---|---|---|
| Capture | [audio_capture.py:88-103](../backend/audio_capture.py#L88-L103), `run()` [161-175](../backend/audio_capture.py#L161-L175) | WASAPI loopback of the playback device + microphone, each 16 kHz mono (`data.mean(axis=1)`), one thread per source. The device is chosen **once at start**. On a device error the thread stops and records `error`; it does not reopen the device. | If Windows switched the playback device mid-call (for example to a headset), meeting audio would go silent for the rest of the meeting. *Possible cause of P3, to be tested.* |
| Source selection | [config.py:31, 41](../backend/config.py#L31) | Default `source = both`, `system_audio = all` (everything the PC plays, not only the meeting app). | Room speech and desktop audio both enter. |
| VAD and segmentation | [audio_capture.py:27-30](../backend/audio_capture.py#L27-L30) | Silero per source. Utterance ends after 0.6 s of pause, soft limit 20 s, hard limit 28 s. Utterances with < 0.2 s of speech are dropped. Phase A (1.4.2) fixed the start of speech after digital silence. | Short backchannels ("ம்") have more than 0.2 s of speech, so they become utterances (P2). |
| Echo / duplicate check | Acoustic: [session.py:561-569](../backend/session.py#L561-L569), [diagnostics.py:60-89](../backend/diagnostics.py#L60-L89), thresholds [141-142](../backend/diagnostics.py#L141-L142). Text: [session.py:628](../backend/session.py#L628), [904-910](../backend/session.py#L904-L910) | Acoustic: spectral-shape correlation, **searched only with the mic 0–500 ms behind the playback** (loudspeaker echo). ≥ 0.6 drops the line; ≥ 0.3 only marks it. Text: compares a *new* mic line with meeting-audio lines that **already exist**, using whole-string similarity > 0.6 (> 0.45 with an echo mark). | Cause of P1: see 3.1. |
| Speaker identity | [session.py:724-753](../backend/session.py#L724-L753), [speakers.py:25-31, 206-223](../backend/speakers.py#L25-L31) | Mic: no tracking, always "You". System: online clustering (join ≥ 0.50, merge ≥ 0.60). Audio < 1.5 s cannot create a new speaker and is attached to the nearest existing one. | P4, P6. |
| Line joining | [session.py:597-618](../backend/session.py#L597-L618) | Same source and speaker, gap ≤ 1.5 s, line ≤ 10 s → recognised again as one line. | Line ends at 10 s or on speaker change explain several mid-phrase ends (P7). |
| Language routing | [session.py:500-519](../backend/session.py#L500-L519) | With meeting languages **en + ta (default), no language detection runs**: every utterance goes to Parakeet Kili. With other languages added, Whisper-small LID runs per utterance ≥ 1.2 s, smoothed per source. | No switching between engines in this meeting. |
| Parakeet Kili | [parakeet.py:149-191](../backend/parakeet.py#L149-L191) | One model for Tamil, English and mixed speech; English in Latin script. The line's language is decided **after** decoding from the script ratio (`mixed` when both scripts ≥ 15%). Custom words are boosted only when actually spoken. | — |
| IndicConformer / Whisper ONNX | `indic.py`, `whisper_onnx.py` | Used only for other chosen languages, "any", the optional translation and the optional second pass. | **Not used** in this meeting if defaults were kept (settings unknown, see 0). |
| Non-speech filter | [session.py:527-537](../backend/session.py#L527-L537) | Drops empty text, and ≤ 2 words when avg log-prob < −1.6. **No filler / backchannel policy.** | P2. |
| Timestamps and order | [session.py:811-827](../backend/session.py#L811-L827), [exporter.py:36-37](../backend/exporter.py#L36-L37) | `t` = utterance start. Lines are appended in **processing order**; export writes them in that order without sorting. | P5. |
| Second pass | [session.py:654-722](../backend/session.py#L654-L722), [config.py:34](../backend/config.py#L34) | Optional Whisper-turbo check of uncertain English Kili words; **off by default**. The first text is kept (`first_pass`, `raw_text`). | Probably not active. |
| Ollama (AI) | [summarizer.py](../backend/summarizer.py), [llm_engine.py](../backend/llm_engine.py) | Summaries, action items, Ask, Catch-up. **No code path rewrites transcript lines** (checked: summarizer, llm_engine, main, assistant). Results are grounded against the lines. | The transcript above is raw recogniser output. Summary prompt [summarizer.py:19](../backend/summarizer.py#L19) says '"You" is the note-taker', so room voices and duplicates labelled "You" are attributed to the user in summaries. |

## 3. Root causes confirmed by evidence

### 3.1 Duplicates are not removed because the text check only looks backwards and compares whole lines (P1)
Evidence: re-running the app's own `_is_echo` logic on the 7 pairs, in the order the lines were stored:

| Pair | Order stored | Text similarity | Word overlap | App check (strict / with echo mark) |
|---|---|---|---|---|
| 03:39 "stuck on it" / 03:38 "stuck on this" | **mic first** | 0.93 | 0.86 | not dropped / not dropped |
| 07:39 identical sentence | **mic first** | 0.99 | 1.00 | not dropped / not dropped |
| 00:40 "What is the doubt for you…" | mic first | 0.43 | 0.75 | no / no |
| 04:42 "hello" | mic first | 0.75 | 1.00 | no / no |
| 02:16 "okay, copy." in a longer line | system first | 0.47 | 1.00 | no / **yes** |
| 07:07 "than there's nothing" in a longer line | system first | 0.36 | 0.67 | no / no |
| 02:59 "This parameter." + more mic words | system first | 0.38 | 1.00 | no / no |

1. **Order:** when the mic line is processed first, the matching meeting-audio line does not exist yet. The two near-identical pairs (0.93, 0.99) passed for this reason alone. Nothing re-checks the mic line when the meeting-audio line arrives.
2. **Whole-line similarity:** when one line holds only part of the other, the ratio stays below 0.6 even with 100% word overlap.
3. **Partial overlap inside one line:** at 02:59 the mic line starts with the remote speaker's "This parameter." and continues with other speech. Dropping the whole line would lose speech, so the fix must work at word level using the word times each line already has.

### 3.2 One-word captions have no handling (P2)
No filter or display rule exists for backchannels: [session.py:527-537](../backend/session.py#L527-L537). They are real sounds, so this is a presentation problem, not a recognition error.

### 3.3 Out-of-order timestamps come from storage order (P5)
Lines are appended when recognition finishes ([session.py:827](../backend/session.py#L827)), and the export does not sort ([exporter.py:36-37](../backend/exporter.py#L36-L37)). All 3 inversions are mic/system pairs that finished together.

### 3.4 The microphone captions the room as "You" (P4)
This is the earlier finding F1/F3 (no voice profile, Source = Both, mic labelled "You"), confirmed again: 29 of 32 lines after the call are mic lines.

### 3.5 Tamil-English handling is one model with no language detection
Confirmed in code (section 2, routing). So **language switching between engines cannot lose words in this configuration.** Errors in Tamil or mixed lines come from recognition of the audio itself, not from routing.

## 4. Root causes that still need testing

| # | Hypothesis | Why it is plausible | Test |
|---|---|---|---|
| H1 | The remote speaker's voice reached the mic directly (same office), not through loudspeakers. Then the mic hears them **before** the meeting app plays them, and the acoustic echo check, which only searches mic-after-playback 0–500 ms ([diagnostics.py:79](../backend/diagnostics.py#L79)), cannot match. | Duplicates exist with no acoustic drop; the mic copy is often shorter or quieter (00:40, 07:07); the content suggests the speaker was nearby. | Meeting JSON: are there `echo` marks on these lines? With Save audio: compute `echo_score` at lags −1.5 to +0.5 s on the raw mic/system pairs. |
| H2 | Loudspeaker echo (no headset) with an echo score between 0.3 and 0.6, marked but not dropped. | Possible on laptop speakers. | Same as H1, plus `benchmarks/echo_calibrate.py` on that PC's speaker setup. |
| H3 | Meeting audio stopped being captured after 11:54 (device switch or device error). | Capture opens the device once and never reopens it. | Meeting JSON `devices`, `source_stats` (dropouts), warnings; ask whether the call was still running after 11:54. |
| H4 | The call simply ended or went quiet after 11:54 and the room talk continued. | The last instruction was "You can check." | User confirmation. |
| H5 | Short fillers are mislabelled by speaker tracking (Speaker 3 = Speaker 2). | Embeddings of < 1.5 s audio are weak; 10 of Speaker 3's 12 lines are fillers. | Labelled speaker benchmark on the saved system audio. |
| H6 | Far-field Tamil on the webcam mic is decoded as English-looking words. | Garbled lines are mostly mic lines (25:15–31:27) and short phrases. Real near-field Tamil (MILE) measured 5.2% WER earlier. | CER on a human-transcribed excerpt of the saved mic audio, headset vs webcam mic. |
| H7 | Technical terms and group names are missing from the recogniser's vocabulary bias. | "elite MB", "USDB", "MPFY", "LHP", "PL standard" do not appear in the default custom words ([config.py:47](../backend/config.py#L47)). The correct spellings are **unknown to me.** | You supply the glossary; measure with `benchmarks/hotword_eval.py` on the saved audio. |
| H8 | Truncations come from the 10 s line limit or a speaker-label change splitting one sentence. | Pairs like 07:09 / 07:15 continue each other under the same label. | Word timings in the meeting JSON. |

Missed speech and latency for this meeting cannot be measured: they need the audio.

## 5. Tamil-English code-switching: answers

| Question | Answer | Basis |
|---|---|---|
| Language detection per recording or per segment? | With en + ta: **none**; one model decodes everything. The label is set per line after decoding, from the script. With other languages: per utterance (≥ 1.2 s), smoothed per source. | session.py:500-524, parakeet.py:186-191 |
| Mixed-language sentences supported? | Yes, in one decode. 12 mixed lines here use the expected form, e.g. "அந்த MGR position-க்கு different modules configure பண்ணிருக்காங்க." Public code-switch set (switch_ta_en): mean WER 10.75% in the 1.4.2 seed sweep. | Transcript; 1.4.2 benchmark |
| Technical English words preserved? | Yes, in Latin script (open, track, limit, order, configure, modules, routing, parameter). Uncommon names are not (H7). | Transcript |
| Tamil in correct Tamil script? | Yes: all Tamil output is in the Tamil Unicode block. The earlier Latin-letter Tamil came from synthetic eSpeak audio (F8), not real speech. | Transcript; diagnosis 10 Dec |
| Does switching lose words? | No engine switch occurs in this configuration. Whether words are lost at all is unknown without audio. | session.py:508-509 |

**Recommended local-first approach:** keep Parakeet Kili as the single engine for en + ta (rule 4: no replacement without comparative tests). Improve what it receives and knows:
1. Clean input: headset mic and the My voice gate.
2. A domain glossary in Custom words and Meeting topic.
3. Use the existing `language_doubt` mark (log-prob < −0.35) to show uncertain lines rather than hiding them.
4. Only if the measured data shows Tamil decoded as English on *clean* audio, test a second-opinion decode of doubtful lines (IndicConformer Tamil, chosen by a shared confidence score) against the benchmark. Expectation, **not measured**: IndicConformer writes English words in Tamil script, so it should be a fallback only, never the main engine for mixed speech.

## 6. Duplicate and unwanted speech: answers

| Possible source | Verdict |
|---|---|
| Mic and system audio capturing the same person | **Yes**, 7 confirmed pairs. Acoustic path unknown (H1 direct voice vs H2 loudspeaker). |
| Audio echo | Possible (H2); the echo marks in the meeting JSON would settle it. |
| Incorrect channel mixing | **No**: sources are captured and recognised separately (audio_capture.py, one stream per source). |
| Speaker diarisation | Not a cause of duplicates (mic lines are not diarised). It may cause the Speaker 2 / Speaker 3 split (H5). |
| Transcript merging | **Yes**, the de-duplication step fails (3.1). |

Filtering background voices and desktop audio without losing participants, using existing features first:
- **Meeting audio only** source when the user is not speaking, or **My voice** plus "Nearby voices: label" (measured earlier: 98.9% of the user accepted, 100% of others rejected).
- **System audio = "apps"** (only Teams/Zoom/browser etc.) to exclude videos and other desktop sound. It exists but has **not been benchmarked**.
- **Never delete:** duplicates and nearby voices should be *marked and folded* in the view and kept in the meeting file.

## 7. Recommended technical solutions

| ID | Change | Where | Risk |
|---|---|---|---|
| S1 | **Two-way, word-level duplicate marking.** When a meeting-audio line is created or updated, re-check mic lines of the last ~15 s (and vice versa). Match by word overlap *and* overlapping word times. Mark duplicated words or lines (`dup_of`) and fold them in the view; keep them in the file. For partial overlap, mark only the overlapping words. | session.py (`_is_echo` and line creation), UI rendering | Must not hide the user's genuine "okay" after a remote "okay": require ≥ 3 matching words or audio evidence. |
| S2 | **Echo check in both directions** (mic up to ~1.5 s *ahead* of playback, for in-room participants). Recalibrate thresholds. | diagnostics.py `echo_score`, ECHO_* | False marks; measure with `echo_calibrate.py`. |
| S3 | **Time-ordered view and export**: sort by `t` (stable) when displaying and exporting; keep `id`s. | exporter.py, UI list insert | Very low. |
| S4 | **Filler folding:** lines that contain only backchannels ("ம்", "உம்", "yeah", "ok") are folded into a small marker in the view; optional setting; always kept in the file and in exports marked as such. | UI + one helper | Low; no audio or recognition change. |
| S5 | Mic labelling / My voice prompt / quick "Meeting audio only" switch (earlier F1, F3). | session.py `_who`, UI | Planned as Phase B. |
| S6 | **Capture device watch:** if the default playback device changes or capture fails, reopen and warn (only if H3 is confirmed). | audio_capture.py | Medium: threading; test with device switches. |
| S7 | Domain glossary (your terms) + Meeting topic. | Settings only, no code | Low; measure false replacements. |
| S8 | Short-utterance speaker labels: lines < 1.5 s inherit the current speaker of that source instead of the nearest centroid (only if H5 is confirmed). | session.py `_speaker_for` | Can hide a real short reply from another person; needs the labelled benchmark. |
| S9 | Summary prompt: describe "You" as "microphone" until My voice is recorded, and skip folded duplicates. | summarizer.py | Low; check summaries on a fixed set. |
| S10 | **Optional, later:** AI-corrected transcript as a *separate* field (`ai_text`) shown side by side. The AI may only re-spell words already present and must never insert words. Raw text and timestamps are never changed. | New, off by default | Requires its own benchmark; not proposed before S1–S7. |

## 8. Prioritised roadmap (each phase: own branch → tests → benchmark → changelog)

| Phase | Content | Proof required before keeping it |
|---|---|---|
| R0 (no code) | Collect data: the 17:06 meeting JSON from the other PC; next meeting with **Save audio ON**; a human transcript for three 5-minute excerpts (call English, mixed Tamil-English, room); your glossary. Also the pending F4 track 05 test. | — |
| R1 | S3 ordering + S1 duplicate marking | Duplicate pairs in this transcript and in the R0 excerpts all folded; **0** non-duplicate words hidden; inversions = 0. |
| R2 | S2 two-way echo check (if H1 is confirmed) | Echo calibration on headset and speaker setups: no new false marks on unrelated speech. |
| R3 | S4 filler folding + S9 summary wording | Shown filler lines ≤ 10% of shown lines; 0 content lines folded (checked against the reference). |
| R4 | S5 mic labelling + meeting-audio-only switch (Phase B) + test of "apps" capture | Room lines labelled "You" ≤ 5%; user's own lines labelled "You" ≥ 95%. |
| R5 | S7 glossary, then F5 utterance length, H8 truncation analysis | Term hit rate up; WER not worse than +0.5 points on stream sets. |
| R6 | S6 device watch (if H3), S8 speaker labels (if H5), diarisation benchmark | Speaker attribution measured on the labelled excerpt. |
| R7 | Code-switch second opinion (only if H6 shows errors on clean audio) | Tamil CER and mixed WER on the real excerpts improve; English WER not worse. |
| R8 | S10 optional AI-corrected view | Correction never adds words (automatic check); WER of the AI view ≤ raw. |

## 9. Benchmark plan and acceptance criteria

**Benchmark set:**
- The R0 recordings: raw mic + raw system WAVs from Save audio, with human references including speaker and approximate times.
- The existing public stream sets (`benchmarks/run_streams.ps1`), used as a regression guard.

**Method:** replay the saved raw audio through the same pipeline (`benchmarks/stream_sim.py` / `transcribe_file.py`) for the baseline (1.4.2) and each change, so the comparison uses identical input.

| Metric | Definition | Tool | Acceptance (proposed) |
|---|---|---|---|
| English WER | Latin-script words vs reference | existing scorers | Not worse than baseline + 0.5 points; target lower. |
| Tamil CER | Tamil-script characters vs reference | existing scorers | Not worse; improvement only claimed with numbers. |
| Mixed accuracy | Word-level WER on mixed lines, plus English-term hit rate inside Tamil lines | scorer + `hotword_eval.py` | Not worse; terms ≥ baseline. |
| Speaker attribution | Share of reference words assigned to the correct speaker/source | new small scorer | Better than baseline; room voices as "You" ≤ 5%. |
| Duplicate rate | Reference utterances shown more than once / all utterances | new small scorer (the logic in `analyse_transcript.py`) | ≤ 1 per 10 minutes; 0 genuine words hidden. |
| Missing speech | Reference speech time with no caption covering it; deletion rate | scorer with word times | Not worse than baseline. |
| Latency | `shown_at − t_end` (already saved per line) | meeting JSON | Median not worse than +0.2 s. |
| CPU / RAM / GPU | Backend process sampled every second during replay and live | new sampling script (psutil + Windows GPU counters) | No change > 10% without an agreed reason. |

## 10. What I need from you

1. From the PC that recorded this meeting: `%LOCALAPPDATA%\LiveMeetingCaptions\transcripts\20261211-17*.json`. It contains confidence values, echo marks, devices and settings. If this meeting itself must not leave that PC, run the next meeting with Save audio ON instead.
2. Was the call still running after 11:54? Was the speaker labelled "Speaker 2" physically in the same office? Headset or laptop speakers on that PC?
3. The correct spellings of the trading terms and group names (e.g. what "elite MB", "USDB", "MPFY", "LHP", "PL standard" should be).
4. The track 05 Save-audio test from the previous diagnosis (F4) is still open.
