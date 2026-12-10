# Live Captions – audio pipeline diagnosis (tests of 10 Dec 2026)

App version under test: 1.4.0 (meeting `20261210-144956`, 24 min 55 s). Diagnostic only: **no application code was changed.**
Scripts and raw results are in [diagnosis-2026-12-10/](diagnosis-2026-12-10/).

## 0. What was tested (reconstructed from the saved meeting)

All three tests ran in **one meeting** with **Source = Both** (microphone and meeting audio on at the same time). The settings
were defaults: model Tamil + English (Parakeet Kili), languages en + ta, no "My voice" recorded, Save audio off.

| Devices | Name | Native format | Dropouts |
|---|---|---|---|
| Meeting audio | Speakers (2- Logi USB Headset H340) | 44.1 kHz, stereo | 0 |
| Microphone | Microphone (Brio 100) – webcam | 48 kHz, stereo | 1 |

| Test | Meeting time | What the captions show was playing |
|---|---|---|
| 1 System audio | 0–356 s | IT Meeting Benchmark v2: track 01 (English sprint) 0–133 s, 02 (Tamil) 141–213 s, first sentence of 03 (code-switch) 214 s, 04 at 223 s, 05 (noisy English) 241–349 s. The mic was also on and captured people talking in the room. |
| 2 Microphone | 356–1197 s | Room conversation in Tamil, then videos played on another device near the webcam mic. |
| 3 System + mic | 1197–1430 s | Cricket commentary (with a Tamil advert) on meeting audio, plus a video near the mic. |

Two observations about the test run itself:
- **Track 04:** the 04 caption lasts 9.9 s and contains only Speaker A's words. That matches the **Speaker A clean stem** (10.0 s), not the overlap mix (12.1 s). Please re-run 04 with `04_English_Overlapping_Speakers_MIX.wav`.
- **Track 05:** captions stop at 108 s of the 125 s track, so playback was probably stopped early. The scores below use only the part that was played.

Only test 1 has reference transcripts. Tests 2 and 3 used unscripted audio, so for them I report measured behaviour (labels, line length, latency, flags), not error rates.

## 1. Benchmark comparison

**Live** = the 10 Dec meeting. **Direct** = the same WAV fed into the same pipeline (`benchmarks/transcribe_file.py`) with no Windows audio path. The Direct result shows what the pipeline does with perfect input, so a gap between Live and Direct points at capture.

| Track (test 1) | Words | Live WER | Live CER | Direct WER | Direct CER | Model only, 8 s windows | Main error |
|---|---|---|---|---|---|---|---|
| 01 English IT sprint (TTS) | 245 | **22.4%** | 15.6% | **24.1%** | 17.3% | **10.6%** | 32–33 deleted words (speech detector) |
| 05 English + low noise (played part) | 212 | **22.6%** | 13.0% | 12.2% (full track) | 4.6% | 14.7% | Live missed 3 stretches of speech |
| 02 Tamil IT (eSpeak Tamil) | 279 | 83.9% | 71.0% | 80.6% | 67.2% | 74.6% | Model writes this voice's Tamil in Latin letters |
| 03 code-switch (1st sentence only live) | 19 | 78.9% | 48.1% | 48.3% (full track) | 25.1% | – | Tamil half in Latin letters; English half correct |
| 04 overlap (live = stem A only) | 48 | 56.3% | 51.3% | 60.4% (mix) | 53.9% | – | Speaker B missing live; mix garbled direct |
| 04A / 04B clean stems | 26 / 22 | – | – | **0.0% / 0.0%** | 0.0% | – | – |

Real human recordings (test pack), recognised directly, with the speech detector compared to fixed windows:

| Real recording | Speech detector (as shipped) | Fixed 8 s windows |
|---|---|---|
| AMI meeting | 21.3% | 30.3% |
| Earnings call | 7.6% | 12.7% |
| Indian-accent English | 7.0% | 10.0% |
| Far room mic | 29.6% | 33.1% |
| Real Tamil (MILE), 1.3.0 file result | 5.2% | – |

### Per-test behaviour

| Measure | Test 1 system | Test 1 mic (unintended) | Test 2 mic | Test 3 system | Test 3 mic |
|---|---|---|---|---|---|
| Lines | 41 | 13 | 51 | 19 | 9 |
| Speaker labels | all S1 (3 voices played) | all "You" | all "You" | S2, S3, S5, S6, S7 | all "You" |
| Lines ≥ 20 s | 0 | 1 | **8** | 3 | 0 |
| Final text after end of speech, median / max | 0.68 / 0.87 s | 0.57 / 1.86 s | 0.78 / 2.14 s | 0.70 / 1.77 s | 0.80 / 0.93 s |
| First word → final text, median / max | 5.6 / 10.0 s | 4.3 / 28.8 s | 9.0 / **30.1 s** | 6.2 / 26.1 s | 7.9 / 16.6 s |
| "Language?" flags | 9 | 8 | 11 | 0 | 0 |
| Echo flags / duplicates of meeting audio | – | 1 flag, 0 duplicates | – | – | 0 / 0 |

Additional observations:
- **Duplicates:** the meeting audio played on the headset, so the webcam mic didn't hear it. No meeting-audio line was repeated as a mic line.
- **Latency:** after speech ends, the final text arrives in under 1 s (median 0.6–0.8 s). Most of the "first word → final" time is how long the person keeps talking. Grey previews cover that gap, but their timing isn't saved, so I couldn't measure them.

Technical terms, track 01 / 05 (live): MT5, CRM, API, cache, staging, regression, "15 minutes" and "5 minutes" were correct. These were missed:

| Spoken | Caption |
|---|---|
| PostgreSQL | "ResQL", "SQL" |
| Redis | "Riddy's", "Riddie" |
| login bug | "Luggenberg", "luggage" |
| four zero one | "for 1" |
| one point three point two | "1.3 point two" |
| six forty-five PM | "6.45 p.m." |

PostgreSQL and Redis are already in the default custom words. On 9 Dec the same words spoken by Windows voices were recognised correctly.

## 2. Where the errors come from

| Stage | Verdict | Evidence |
|---|---|---|
| Capture / loopback / resampling | Mostly fine. One unexplained loss in test 1 (track 05, F4). | Track 01: live 22.4% equals direct 24.1%. 30% volume plus 16→44.1→16 kHz resampling gave no change (11.8% vs 12.2%). 0 system dropouts. |
| Source mixing | Not mixed: separate streams, no echo duplicates. But the mic captures the whole room (F1, F3). | 0 duplicates; 73 room / other-device lines labelled "You". |
| Speech detection (VAD) | **Main word loss on clean audio (F2).** | Model on 8 s windows: 10.6%. With the app's VAD: 23.7%. With the digital-silence skip removed: **7.8%**. |
| Segmentation and line building | Long lines and mixed talkers (F5). Line joining is not the cause of lost words. | Joining on 24.1% vs off 24.9%. Lines up to 28 s. |
| Model inference | Limits: overlapping speech (F6), synthetic Tamil voice (F8), unusual pronunciations of terms (F9). | Overlap stems 0% alone, 60% mixed. eSpeak Tamil is 74.6% even on fixed windows. Real Tamil 5.2%. |
| Post-processing | Small number and time formatting issues (F11). | "6.45 p.m.", "1.3 point two". |
| Language detection | Works for en/ta. The "language?" mark correctly flagged 8 of the 9 eSpeak-Tamil lines that came out in Latin letters. | – |
| Speaker identification | Mic: none (F1). Meeting audio: unreliable split (F7). | – |

## 3. Findings, by priority

### Critical

**F1. Every microphone sound is captioned as "You": people nearby and other devices' audio included.**
1. *Evidence:* 73 of 73 mic lines were labelled "You".
   - Test 1 was meant to be meeting audio only, yet 13 lines of room conversation were captioned as "You".
   - Test 2 had 51 lines from room talk and a video on another device, all "You".
   - Line 75 joins a person's Tamil and a video's English in one "You" line.
2. *Code:*
   - [session.py](../backend/session.py) `start()`: `_diarize = {"system"}` when Source = Both, so the mic never gets speaker tracking.
   - `_who()` returns "You" for every mic line.
   - `_voice_gate()` does nothing without "My voice": no `voices.json` exists on this PC.
   - Default mic = Brio webcam, which hears the whole room.
3. *Root cause:* without a voice profile, the app assumes anything the mic hears is the user. The webcam mic makes this worse.
4. *Proposed fix:*
   - (a) When Source = Both and no voice is recorded, label mic lines "Microphone" instead of "You", and show a one-time prompt to record My voice. The nearby-voice gate already exists and is measured: 98.9% of the user accepted, 100% of others rejected.
   - (b) Recommend the headset mic, using the existing Compare microphones feature.
   - (c) Optional: run speaker tracking on mic lines too, so different nearby people get different labels.
5. *Side effects:*
   - A badly recorded voice profile could label the real user "Nearby". The existing "uncertain" band covers this.
   - (c) adds one speaker-embedding pass per mic line, a small amount of CPU.
6. *Verify:* replay test 2 after recording My voice. Count mic lines labelled "You" that are not the user (target ≤ 5%) and the user's own lines labelled "You" (target ≥ 95%), using `benchmarks/voice_gate_eval.py` on the saved mic audio.

### High

**F2. The speech detector misses the start of speech after true digital silence.**
1. *Evidence (track 01, direct, same audio and model):*

   | Setup | WER | Deleted words |
   |---|---|---|
   | Model on fixed windows | 10.6% | 3 |
   | Pipeline as shipped | 24.1% | 32 |
   | Pipeline with the digital-silence skip patched to 0 (this process only) | **7.8%** | 3 |

   - Examples of lost speech: "We reproduced", "Can we include the fix in version one point three point two", "Some users".
   - Real recordings with the same patch: AMI 21.3% → 21.3%, earnings call 7.6% → 8.1% (one word), so no clear regression.
   - The noisy version of track 01 (no digital silence) loses nothing.
2. *Code:* [audio_capture.py](../backend/audio_capture.py) `_speech_prob()`: `return 0.0 if rms < DIGITAL_SILENCE else self.vad(...)`.
3. *Root cause:*
   - During exact silence the Silero model is not called, so its recurrent state stays as it was at the end of the previous speech.
   - When speech resumes, the stale state delays the start detection.
   - Meeting apps (Teams, Meet, Zoom) also send true digital silence between talkers, so this is not only a synthetic-audio issue.
4. *Proposed fix:* feed silent blocks to Silero (cheap: 32 ms blocks), or reset its state after more than about 0.3 s of digital silence. Keep the RMS check only for the level meter.
5. *Side effects:*
   - Slightly more CPU (VAD runs on silence).
   - Must confirm no extra false utterances on silence or hum (the energy fallback is unchanged).
6. *Verify:*
   - `probe_segments.py` on track 01: target ≤ 10% WER, ≤ 5 deletions.
   - Full stream benchmark (`benchmarks/run_streams.ps1`) on AMI, Earnings-22, EdAcc, MILE and switch_ta_en: no set worse by more than 0.5 points.

**F3. The room microphone is open during meeting-audio tests (Source = Both by default).**
1. *Evidence:* the 13 test-1 mic lines above; 8 were Tamil chatter flagged "language?".
2. *Code:* `config.py` default `"source": "both"`.
3. *Root cause:* there's no "my mic is muted" state. The app captions the mic whenever anyone in the room speaks.
4. *Proposed fix:*
   - Show the active sources prominently on the Live tab with a one-click "Meeting audio only" switch.
   - Optional: mute mic captions automatically while the user's meeting app has its mic muted. Feasibility needs checking; Windows exposes the mute state only per device.
5. *Side effects:* none for existing users if the default stays as it is.
6. *Verify:* repeat test 1 with "Meeting audio only". Expect 0 mic lines.

**F4. Live test 1 lost three stretches of speech that the direct run kept (track 05).**
1. *Evidence:*
   - Live, played part: 22.6% WER with 14 deletions. Direct: about 12%.
   - Live has no captions at 4.7–6.8 s, 46.9–49.7 s and 59.8–62.9 s of the track, where the direct run has speech.
   - Playback volume and resampling are ruled out (tested above).
   - This was the period of heaviest mic activity: 10 mic lines, including a 27 s line.
2. *Code:* capture threads in `audio_capture.py` (one per source) share the CPU with recognition in `session.py`.
3. *Root cause:* **not proven.**
   - Candidates: the capture thread falling behind under load, Windows communications ducking, or a playback app effect.
   - Only buffer-overflow dropouts are counted (0 here).
4. *Proposed next step (diagnostic, before any fix):*
   - Repeat test 1 with **Save audio ON**, once with the mic on and once with "Meeting audio only".
   - Run the saved raw `system` recording through `transcribe_file.py`.
   - If the saved audio gives the live result, the audio was already missing at capture. If it gives the direct result, the loss is in live timing.
5. *Side effects:* none (measurement only).
6. *Verify:* the experiment above.

**F5. Lines up to 28 s, and different talkers in one line.**
1. *Evidence:*
   - 8 mic lines ≥ 20 s in test 2, and 3 system lines in test 3.
   - Final text up to 30 s after the first word.
   - Line 107 runs a Tamil advert straight into English commentary in one line.
2. *Code:* `audio_capture.py` `SOFT_MAX_S = 20`, `HARD_MAX_S = 28`. There is no speaker-change check inside an utterance.
3. *Root cause:* continuous audio (video narration, commentary over crowd noise, music) has no 0.6 s pause, so the utterance runs to the hard limit.
4. *Proposed fix:*
   - Lower the soft limit to 10–12 s and cut at the lowest-VAD block.
   - Optionally split when the speaker embedding of the second half differs.
5. *Side effects:* more mid-sentence cuts. Earlier tuning found 10 s best for line joining (`TURN_MAX_S`), but the utterance limit was not tuned.
6. *Verify:* stream benchmark WER (no worse than +0.5 points) plus the share of lines over 12 s on the test 2/3 style audio.

### Medium

**F6. Overlapping speakers are not separated.**
- *Evidence:* each stem alone scores 0%. The mix scores 60% direct, with both speakers merged into one garbled line.
- *Root cause:* a single-stream recogniser.
- *Proposed fix:* first flag overlapped lines (the `overlap` flag exists but is set only by the mic voice gate). Speech separation is a research item and is not recommended without a benchmark.
- *Verify:* re-run the 04 mix live and score each speaker against its stem.

**F7. Speaker splitting on meeting audio is unreliable.**
- *Evidence:*
  - 3 synthetic voices were labelled as one speaker (S1).
  - The cricket audio got 5 labels for what sounds like 2–3 commentators plus an advert (unverified: no labels).
  - On 9 Dec, 4 AMI speakers got 6 labels.
- *Code:* `speakers.py` `SAME_SPEAKER = 0.50`, `MERGE_SPEAKERS = 0.60`.
- *Proposed fix:* build a labelled speaker benchmark first (AMI has speaker labels) and measure the diarisation error rate before tuning thresholds. Synthetic voices from one engine are not valid for this.
- *Verify:* that benchmark.

**F8. The synthetic Tamil test audio cannot judge Tamil accuracy.**
- *Evidence:*
  - eSpeak Tamil scores 74.6% even on fixed windows.
  - The model writes it in Latin letters ("Vanakham. El Aram Vandutingala…"), and these are phonetically right.
  - Real Tamil (MILE) scores 5.2%. On 9 Dec, real Tamil over meeting audio came out near perfect.
- *Proposed fix:* none in code. Record real Tamil and Tamil-English speakers (the pack's own README recommends this).
- *Verify:* score those recordings.

**F9. Technical terms fail when the pronunciation is unusual.**
- *Evidence:* PostgreSQL 0 of 2, Redis 0 of 3, "login bug" 0 of 2, although PostgreSQL and Redis are custom words. The same words in Windows voices were correct on 9 Dec.
- *Code:* `context_bias.py`. The bias is accepted only if it completes a phrase within a 2.5-nat margin.
- *Proposed fix:* measure with real speakers first. If still missed, allow user-supplied sounds-like aliases (e.g. "riddies → Redis").
- *Side effects:* false replacements; measure with `hotword_eval.py`.

**F10. The microphone in use is a webcam.**
- *Evidence:* Brio 100 is in use; the headset mic is unused (the Phase 2 finding). Compare microphones has not been run yet.
- *Proposed fix:* run Compare microphones ("I speak" and "Someone near me speaks") and switch to the recommended mic.

### Low

**F11. Number and time formatting.**
- "six forty-five PM" → "6.45 p.m." (should be "6:45 PM").
- "one point three point two" → "1.3 point two".
- "four zero one" → "for 1".
- *Code:* `itn.py`. Test with the ITN unit tests plus these phrases.

**F12. Echo label false positive.**
- One mic line (score 0.30, exactly the threshold) was marked as echo while different content was playing. It was not removed, only marked.
- *Proposed fix:* recalibrate with `echo_calibrate.py` on headset and speaker setups.

**F13. Diagnostic gaps.**
- Preview times and warnings are not saved with the meeting.
- Save audio was off, so the live audio cannot be re-analysed.
- *Proposed fix:* store preview timestamps and warnings in the meeting file (small change), and use Save audio for all test runs.

## 4. Improvement roadmap (each step: change → benchmark → keep only if better)

| Phase | Goal | Work | Proof required |
|---|---|---|---|
| A (next) | Clean system audio, no lost words | F2 VAD fix. F4 experiment with Save audio on. | Track 01 ≤ 10%. Stream sets no worse than +0.5 points. F4 cause identified. |
| B | Stop unintended mixing / room voices | F1 (a)+(b), F3 source switch, F10 mic choice | Test 2 repeat: ≤ 5% non-user lines labelled "You". Test 1 repeat: 0 mic lines. |
| C | Low latency and readable lines | F5 utterance limit, F13 preview timing logged | Share of lines over 12 s, first-word-to-final median, stream WER. |
| D | Mic clarity and noise | Existing optional enhancement (GTCRN) re-measured on the new real recordings only | WER on real noisy mic recordings. Enhancement stays off unless it helps. |
| E | English / Tamil / code-switch accuracy | Real-speaker recordings of the 3 scripts (F8). Then F9 aliases if needed. | Real Tamil CER, code-switch WER, term hit rate. |
| F | Speaker attribution | Labelled diarisation benchmark, then threshold tuning, mic-side tracking (F1c, F7), overlap flag (F6) | Diarisation error rate on AMI. Overlap test with stems. |

No model is added or replaced in phases A–C. Each phase is on its own branch, with tests and a changelog entry.

## 5. How to repeat the next test so it gives clear answers

1. Settings: **Save audio ON**. Record **My voice** first.
2. Test 1: Source = **Meeting audio only**. Play tracks 01, 02, 03, the **04 MIX**, then 05, each to the end.
3. Test 2: Source = **Microphone only**. You read a script, then someone near you reads a script (write both scripts down).
4. Test 3: Source = **Both**. Play track 01 while you read your script.
5. Send the meeting file and the recordings folder.
