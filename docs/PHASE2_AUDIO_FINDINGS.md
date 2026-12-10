# Phase 2 – microphone and audio pipeline investigation (1.3.1, this PC)

PC: Intel i5-14600, Windows 11, no NVIDIA GPU. Devices: Brio 100 webcam (microphone), Logi USB Headset H340
(speakers + microphone), Realtek speakers.

## Inspected and measured

| Item | How | Result | Problem? |
|---|---|---|---|
| Device selection | code + Windows defaults | app always uses the **Windows default** devices; default mic = **Brio 100 webcam**, default speaker = **Logi headset**; the headset's own mic is not used | **Confirmed configuration problem** (see C1/C2) |
| Native formats | GetMixFormat | mics: 2 ch 48 kHz float (plain format, handled by audio_fix.py); speakers: 2 ch 48 / 44.1 kHz | no |
| Resampling / channel mixing / PCM conversion | `conversion_check.py`: real speech played at −50 dBFS, captured by the app's capture code | identical recognised text; 29 dB SNR after a linear-filter fit (3 resampling stages in the test chain) | no |
| Capture buffer / dropped audio | `capture_dropouts.py`: 20 s per run, idle and with the speech model on all cores, 32 ms and 500 ms buffers | **0 discontinuities** in all runs, 99–100% of samples received | not on this PC; dropouts are however **hidden** by the app (warning suppressed) → not observable on other PCs |
| Levels, noise, clipping | `mic_compare.py`, both mics at the same time, 15 s | background −75 dBFS (quiet room), peaks −45 dBFS, clipping 0% | no (room quiet at that moment) |
| Nearby speech pickup (webcam vs headset mic) | `mic_compare.py` | **not measurable**: nobody spoke during the 15 s | pending – needs a test with people talking |
| VAD / segmentation / model input | 1.1 review: stream tests, 81 automated tests | quiet speech found (VAD gain), sentence lines, 16 kHz mono float to the models | fixed earlier |
| Meeting-audio path end to end | user's test with the test pack (meeting audio) | live = direct-file results on every English/Tamil track (e.g. track 01 2.1% = 2.1%) | no |

## Confirmed problems
* **C1** Captions use the Brio webcam microphone (far from the speaker, hears the room) while the user wears a
  headset with its own microphone. Consistent with nearby conversations captioned as "You" in the user's test
  (19 such lines). Accuracy effect on the user's voice: still to be measured with speech.
* **C2** No device choice in the app: microphone and meeting-audio device are always the Windows defaults.
* **C3** Capture dropouts are suppressed (`warnings.filterwarnings("ignore", "data discontinuity")`): if they occur
  on a slower PC, words are lost silently.
* **C4** The audio check does not report device names, native format, dropped blocks, or what was recognised from
  each source.
* **C5** Only raw audio is saved when recording is on; the processed audio the model received is not (rule 10).

## Not confirmed on this PC
Capture dropouts, resampling/conversion damage, clipping, high background noise, meeting-audio path errors.
The reported "increase" → "comes" / "more or less" → "moral as" did not occur on the meeting-audio path; the
microphone path with speech has not been measured yet.
