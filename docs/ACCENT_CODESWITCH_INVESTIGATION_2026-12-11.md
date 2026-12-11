# Tamil-English Accent and Technical Vocabulary Recognition: Investigation Report

Date: 11 Dec 2026 · Branch `transcript-quality-p1` · **No source code was changed.**
Scripts and raw results: `docs/accent-investigation-2026-12-11/`.

## 0. Ground rules and limits of this report

- **The meeting audio was not available.** It was recorded on another PC. So the reported examples cannot be checked:
  - "hacker" heard as "backer";
  - "work ஆக வரான் bro" heard as "வக்காவரம் bro வக்காவரம் bro".
- The "intended" words are the user's recollection. **They are not treated as correct anywhere in this report.**
- Every number below comes from recordings already on this PC, run through the app's own engine code, one engine at a time, nothing else running:
  - `edacc_indian`: 30 natural, unscripted conversational clips by Indian speakers of English (2.95 min).
  - `mile_tamil`: 30 read Tamil clips (2.82 min).
  - `switch_ta_en`: 15 clips, each one Tamil sentence followed by one English sentence (2.37 min).
- **Important gap: there is no natural, within-sentence Tamil-English recording on this PC.**
  - The `switch_ta_en` clips were made by joining two separate recordings, so the language switches only between sentences.
  - The pattern in the meeting ("work ஆக வரான் bro") switches within a sentence, and it is not tested here.
  - Section 5 is the plan to fix this gap.
- The test sets are small (about 3 minutes each). Differences of under about 1 percentage point are not meaningful.
- Hardware: Intel i5-14600 (20 threads), 15.7 GB RAM, Intel UHD 770 graphics.
  - No CUDA, so every engine runs on the CPU.
  - GPU use is 0 for all engines.

## 1. Which engine handles what today (from the code)

| Meeting language setting | Engine actually used |
|---|---|
| Tamil + English (any language choice: Auto, English or Tamil) with the default Kili model | **Parakeet Kili** for everything, with no language detection |
| Hindi, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi | IndicConformer |
| Other languages, "any", translate, or the optional verify pass | Whisper |

- **The language setting does not affect Tamil/English results.** Auto, English and Tamil all go to the same Kili decoder. Kili labels the language only after recognition, from the script mix.
- **IndicConformer-Tamil is installed but never used by the app.** Tamil is always routed to Kili first.

Custom words, by engine:

| Engine | How custom words reach it | Limits |
|---|---|---|
| Kili | Context boost of 1.5 per token. The boosted result is kept only if it adds whole custom words and the model's own score drops by no more than 2.5 per word. | Can **swap** a word, never **insert** one. No "sounds-like" spellings. |
| Whisper | Given as its prompt text | Only used for Whisper languages |
| IndicConformer | Not passed at all | n/a |

Other points from the code:

- **Text clean-up:**
  - Number conversion never alters Tamil text. It converts English number words inside mixed lines, e.g. "twenty five thousand" → "25,000".
  - Spelling correction only touches custom words.
  - No other Tamil or English text rewriting was found.
- **Cutting the audio into lines:**
  - Audio is cut at pauses of 0.6 s or more.
  - Lines over 20 s are cut at a pause of 0.15 s or more.
  - Lines reaching 28 s are cut wherever they are, which can split a word.
  - A switch from Tamil to English inside continuous speech is **not** a cut point, so it stays inside one decoding window. That is good: the model sees both sides of the switch.
  - The risk is short, isolated phrases (under about 1.5 s). They are decoded without any surrounding context.
  - When lines are joined, the joined audio is recognised again as one piece rather than glued together as text. So joining cannot by itself cause a repeated phrase like "வக்காவரம் bro வக்காவரம் bro". Without the audio, the cause of that repetition is unknown.
- **Raw output is kept:**
  - `raw_text`: the result before any custom-word boost.
  - `first_pass`: the result before verification.

## 2. Measured results

### 2.1 Accuracy

WER = share of words wrong. CER = share of characters wrong. Lower is better.

| Engine | Indian-accent English (WER / CER) | Tamil (WER / CER) | Switch set: Tamil part (CER) | Switch set: English part (WER) | Switch set: English words kept |
|---|---|---|---|---|---|
| **Parakeet Kili** (current) | **7.4% / 4.8%** | 5.6% / 3.4% | 3.3% | **21.8%** | **87%** |
| IndicConformer-ta | unusable (all output in Tamil script) | **3.8% / 1.9%** | **2.2%** | 100% (English dropped) | 0% |
| Whisper small | 14.2% / 9.5% | 45.8% / 32.9% | 39.4% | 87.6% | 14% |
| Whisper large-v3-turbo | 11.5% / 7.6% | 20.6% / 13.8% | 39.2% | 78.2% | 24% |
| Turbo with language detection | n/a | n/a | 39.2% | 78.2% | 24% |
| Turbo forced to Tamil | n/a | n/a | 12.8% | 100% (English dropped) | 0% |

Typical mixed-clip outputs:

```
Reference: …வெடித்து சிதறி OR A SWITCH BOARD THAT COMES UP …
Kili:      …வெடித்துச் சிதறி. or a switchboard that comes up …     (both languages)
Turbo:     or a switchboard that comes up …                          (Tamil half missing)
Indic-ta:  …வெடித்துச் சிதறி                                          (English half missing)
```

What these results show:

- **Whisper keeps only one language per window.** On mixed clips it writes either the Tamil half or the English half and drops the other. Its Tamil is also poor, with misspellings such as சொட்கலை for சொற்களை.
- **Language detection makes no difference** (the turbo rows give identical results).
- Whisper is not suitable for Tamil-English speech, as a main engine or as a backup.

### 2.2 Speed and resources

| Engine | Seconds of processing per second of audio (lower = faster) | CPU threads busy while working | RAM after loading / after use | Load time | Size on disk |
|---|---|---|---|---|---|
| Kili | 0.028–0.034 | about 9 of 20, in short bursts | 0.68 / 1.13 GB | 1.0 s | 1.0 GB |
| IndicConformer-ta | 0.020–0.021 | about 9 of 20, in short bursts | 0.17 / 0.31 GB | 0.5 s | 0.26 GB |
| Whisper small | 0.36–0.71 | **19 of 20** | 0.43 / 0.90 GB | 1.4 s | 0.24 GB |
| Whisper large-v3-turbo | 0.66–**1.18** | **19 of 20** | 1.48 / 2.43 GB | 2.7 s | 1.1 GB |

- Whisper turbo runs at or slower than real time on Tamil and uses the whole CPU.
- It cannot run alongside Kili all the time without delaying the live captions and the second audio source.

## 3. Why Tamil-accented English is misrecognised (finding 1)

1. **On natural Indian-accent English, most errors are small words, not technical terms.**
   - Kili's 7.4% WER is mostly fillers, "you know", contractions ("wanna" → "want to") and dropped short words.
   - Only **6 content words** out of about 410 were wrong:

   | Said | Kili wrote |
   |---|---|
   | kadai | கணயி |
   | specials | auspicious |
   | lasagna | lasagna's |
   | kinds | kind |
   | took | to |
   | wanna | want to |

2. **Writing English in Tamil script (Kili-specific).**
   - Kili is a Tamil fine-tune of a multilingual model.
   - When an English word sounds Tamil-like, it can write it in Tamil script: "so" → ஸோ, "you know" → எனோ?, "kadai" → கணயி.
   - This happened in 2 of 30 English clips.
   - The same mechanism could explain an English word being absorbed into a nearby Tamil word, as in "work ஆக" → "வக்காவரம்". This is a hypothesis only; it is unverified without the audio.
3. **Sounds the model mishears with no context to help.**
   - "hacker" → "backer" would be a h/b confusion at the start of the word.
   - Neither engine has any knowledge of the meeting topic.
   - Short, isolated lines give the model the least context.
   - This is likely but unverified.
4. **Meeting audio conditions** (not measured here):
   - distant microphones, echo, overlapping talk, compressed call audio.
   - These make all of the above worse. The earlier meeting audit showed many short, overlapping lines.

## 4. Which existing engine is best (finding 2)

**Parakeet Kili, the current default, is the best overall engine on this PC.**

- It is the only engine that keeps both languages in mixed speech.
- It is the best on Indian-accent English.
- It is about 30 times faster than real time.

IndicConformer-ta is more accurate on pure Tamil (CER 1.9% vs 3.4%), but it deletes all English. It is only useful as a Tamil-only second opinion (Section 6, step D).

**Recommendation: keep Kili. Do not change the default engine.**

## 5. Can custom vocabulary help? (finding 3)

Experiment (`vocab_bench.py`, `vocab_diag.py`):

1. Best-case vocabulary: give Kili the exact English words it got wrong ("kadai, kinds, lasagna, specials, took, wanna").
2. Then give it the app's default technical words plus 8 more ("hacker, server, routing, …"), 29 words in total, on Tamil and mixed speech, to check for harm.

| Test | Without words | With words |
|---|---|---|
| Indian-accent English WER | 7.38% | 7.38%: **0 words recovered**, 0 wrong insertions |
| Tamil CER | 3.35% | 3.35%: **no change to any Tamil** |
| Switch set CER | 9.58% | 9.58%: no change |
| Decoding time (3 min of audio) | 1.5 s | 3.1 s (negligible) |

Raising the boost from 1.5 up to 5.0 also recovered nothing:

- "specials", "lasagna" and "kinds" never changed.
- "kadai" changed from Tamil script கணயி to Latin "Kanay", but still not to the correct word.

Conclusion:

- **A word list fixes vocabulary gaps, not accent errors.** It only works when the model already partly heard the word.
  - Real jargon, such as trading terms, product names and people's names, is where it helps.
  - Accent mishearings such as "kadai" and "specials" are not fixed.
- **It is safe for Tamil.** It did not alter any Tamil output or add English into Tamil speech. It costs very little time.
- **"Sounds-like" spellings are not supported today.** Example: "backer" displayed as "hacker" only for the user's listed terms.
  - They would have to be a separate, opt-in feature that also keeps the raw text.
  - That feature would replace words, so it must be visible to the user and reversible.
- Whether the user's trading glossary helps can only be measured on the user's own recordings (Section 7).

## 6. Is multi-engine recognition feasible? (finding 4)

| Approach | Result on Indian-accent English (Kili alone: 7.4%) | Cost |
|---|---|---|
| Best possible pick of Kili vs Whisper turbo per clip (not achievable in practice) | 6.8% | turbo on every line: 19 threads, 2.4 GB |
| Re-read with turbo when Kili's lowest word confidence is under 0.5 / 0.7 / 0.9 | **7.6% / 9.9% / 11.3% (worse)** | 5–20 of 30 clips re-read |
| Re-read with turbo only when an English line contains Tamil script | 6.8% (2 clips, too few to be sure) | rare |
| Existing *verify* option (turbo suggests, Kili's own scoring must agree; earlier test) | 6.99% (2 fixed, 1 made worse) | about 5–7 s per re-read line |

- **Simply switching to Whisper when Kili is unsure makes results worse.** Whisper is wrong more often than Kili on this speech.
  - A second engine is only useful as a *suggester* whose suggestion the main model must also accept. The existing verify pass already does this, for English-only lines.
- **For Tamil and mixed lines, Whisper is never a useful backup** (Section 2.1).
  - The only competent second opinion is IndicConformer, and only for the Tamil-script words.
  - It is cheap: about 0.02 s per second of audio and 0.3 GB.
  - It would need word-level alignment and Kili's own scoring as referee.
  - This is untested research.
- **Resources:**
  - Running Whisper turbo on every line is not feasible on this PC.
  - Running it on a few doubtful lines, after the line is shown, is feasible. That is how verify works today.
  - IndicConformer as a second opinion on Tamil spans is cheap enough to run on every doubtful line.
  - There is no GPU on this PC to offload work.

**Multi-engine recognition should not be on by default.** Any form of it must stay optional and be measured on natural recordings first.

### Local AI (Ollama) correction

- Not recommended now.
- Without real alternatives from the speech engine, the language model would be guessing words from context. That is exactly what the restrictions forbid.
- It becomes acceptable only if:
  - it may choose only among alternatives the engines actually produced, word for word;
  - its choice is shown as a suggestion, not written into the transcript;
  - the raw text is always kept.
- Kili's current decoder produces only one result per line, so that precondition is not yet met.

## 7. Plan for testing with natural recordings (finding 5)

1. **Collect:**
   - 2–3 hours of the team's own meetings, recorded with everyone's consent and with the app's *Save audio* option, which keeps raw and processed audio separately. Include:
     - headset and laptop-microphone recordings;
     - call audio (Teams/Meet);
     - at least 6 speakers.
   - Content should include natural Tamil-English mixing, trading/technical terms, names and numbers.
2. **Cut** into 5–20 s clips. Tag each clip with:
   - type: English, Tamil, mixed within a sentence, or switching between sentences;
   - source: microphone or meeting audio;
   - whether speech overlaps.
3. **Write reference transcripts:**
   - Two bilingual annotators per clip, with disagreements resolved by discussion.
   - Rules:
     - English words in Latin script;
     - Tamil words in Tamil script;
     - no translation;
     - fillers marked;
     - unclear words marked `[?]`.
   - The suspected words ("hacker", "work ஆக வரான்") are tested only if they actually occur in these recordings.
4. **Split** 50% tuning / 50% held-out test. Thresholds are only chosen on the tuning half.
5. **Metrics:**
   - mixed error rate: CER on Tamil words, WER on English words;
   - share of English words written in Tamil script;
   - glossary-term recall and false insertions;
   - repeated or invented phrases per hour;
   - caption delay;
   - CPU and RAM use.
6. **Run:**
   - every engine;
   - Kili with and without the glossary;
   - the verify option;
   - any new option, compared against current Kili.
   - Use the existing `benchmarks/run_benchmark.py` with the scripts in this folder.
7. **Adoption rule:**
   - An option becomes the default only if it improves the held-out mixed error rate, makes no category worse by more than 0.5 points, and keeps caption delay under 1 s.
   - Otherwise it stays optional or is dropped.

## 8. Recommended implementation strategy (finding 6)

Do these in order, each as a separate optional change, with the raw text always kept:

| Step | What | Why / evidence | Default |
|---|---|---|---|
| A | Record and label a natural test set (Section 7) | Nothing else can be judged reliably without it | n/a |
| B | Load the team's trading glossary as custom words | Safe for Tamil (measured); helps with jargon only; very cheap | On once the glossary is supplied |
| C | Show low-confidence words in the transcript (e.g. dotted underline, with the raw word on hover). Text is never changed. | Lets readers see doubtful words such as "backer" without anything being silently replaced | On |
| D | Script check: when Kili writes a short Tamil-script word inside an English sentence, score a Latin-script reading with Kili's own scoring and offer it as a suggestion | Targets the measured ஸோ / எனோ? type of error | Off, until tested |
| E | Extend the verify option to mixed lines, using IndicConformer only for Tamil-script words, with Kili's own scoring as referee | The only cheap, competent second opinion for Tamil | Off (research) |
| F | "Sounds-like" mappings for glossary terms, shown as suggestions | Possible fix for "hacker"/"backer" type errors | Off, until recordings prove the need |
| G | Local AI choosing between engine alternatives | Needs real alternatives first (not yet available) | Not now |

**Not recommended:**

- making Whisper the main or always-on second engine (worse accuracy, full CPU use);
- routing Tamil to IndicConformer (drops English);
- relying on Whisper language detection;
- translating English technical words into Tamil;
- any cloud speech service.

The repeated phrase "வக்காவரம் bro வக்காவரம் bro" needs the audio before it can be diagnosed. With the audio, check:

- whether the phrase was actually said twice;
- whether the microphone and meeting-audio channels both picked it up (Phase 1 now flags these as repeats);
- whether it is a decoder repetition.

## 9. Reproduce

```
cd docs/accent-investigation-2026-12-11
<venv python> accent_bench.py kili results/kili.json edacc_indian mile_tamil switch_ta_en
cd results && <venv python> ../score.py && cd ..   # scores every engine and simulates the backup rules
<venv python> vocab_bench.py results/vocab.json
<venv python> mem.py kili|indic|small|large-v3-turbo
```

- RAM was measured separately with `mem.py`, because the main benchmark's memory reading returned 0.
- The scripts import the app's own engine code read-only and write only to the output paths given.
