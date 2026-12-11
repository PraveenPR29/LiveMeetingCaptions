"""Caption session: audio capture -> segmentation -> language routing -> speech recognition -> caption lines.

Pipeline (v1.1)
  1. audio_capture.SourceStream (one per source, own VAD state) cuts each source into utterances.
  2. The transcriber thread takes utterances in order. An utterance from the same source and speaker that starts
     within TURN_GAP_S of the previous one continues that caption line: the whole line's audio (up to
     TURN_MAX_S) is recognised again, so every word gets its full sentence as context, and the UI gets a
     'line_update' with the new text. Otherwise a new line starts. (v1.0 made one line per utterance: a short
     pause split sentences into fragments recognised without context.)
  3. recognize(): picks the engine for the language (route), decodes, applies the engine's own junk filter.
       auto (meeting languages English/Tamil only) -> Parakeet Kili (handles both and code-mixing, no guessing)
       auto with other meeting languages -> Whisper-small language ID (restricted to those languages, smoothed
           per source), then Kili for en/ta, AI4Bharat IndicConformer for Indian languages, Whisper turbo else
       a chosen language -> its engine; 'any' -> Whisper Large v3 Turbo with unrestricted detection
     Language state is kept per source (microphone and meeting audio never influence each other).
     If an engine cannot be loaded, captions for that language pause with a visible warning; another
     language's model is never used silently.
  4. Live preview ('partial'): only when no finished utterance is waiting, so it never delays final captions.
"""
import json
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from audio_capture import AudioCapture, SAMPLE_RATE
from config import DATA_DIR, MODELS_DIR, TRANSCRIPTS_DIR
from context_bias import apply_spelling, parse_custom_words
import dedupe
from diagnostics import ECHO_DROP, ECHO_THRESHOLD, WavWriter, echo_score
from transcript_view import MEETING_LABEL, MIC_LABEL, display_who
import verify
from itn import numbers_to_digits
from speakers import SpeakerEncoder, SpeakerTracker, VoiceProfiles
import indic
import parakeet
from vad import SileroVAD
from whisper_onnx import LANG_NAMES, WhisperONNX

MODEL_REPOS = {
    "tiny": "onnx-community/whisper-tiny",
    "base": "onnx-community/whisper-base",
    "small": "onnx-community/whisper-small",
    "large-v3-turbo": "onnx-community/whisper-large-v3-turbo",
}
PARAKEET = "tamil-english"       # Parakeet Kili: Tamil + English (code-mixed)
LIVE_PREVIEW_MODEL = "small"     # fast Whisper for the grey preview when a large Whisper does the final text
LID_MODEL = "small"              # spoken-language identification (restricted to the meeting languages)
OTHER_LANGS_MODEL = "large-v3-turbo"
SMALL_MODELS = ("tiny", "base", "small", PARAKEET)
WHO = {"system": MEETING_LABEL, "mic": MIC_LABEL}   # "You" only for the enrolled, recognised voice
PARTIAL_EVERY_S = 2.0
PARTIAL_EVERY_FAST_S = 0.8       # Parakeet / IndicConformer: ~0.1-0.3 s per preview
PARTIAL_MIN_S = 0.8
TURN_GAP_S = 1.5                 # pause that still continues the same caption line (same source + speaker)
TURN_MAX_S = 10.0                # longest audio recognised again as one line (best of 10/15/25 s on all stream sets)
MAX_JOIN_SILENCE_S = 0.5         # silence inserted between joined utterances (the real pause may be longer)
LID_MIN_S = 1.2                  # shorter utterances keep the source's current language
LID_SWITCH_PROB = 0.75           # a language switch needs this confidence, or two utterances in a row
KILI_LANGS = {"en", "ta"}
LEVEL_TARGET = 0.08              # speech RMS every utterance is levelled to before joining
BACKLOG_WARN_S = 30.0            # warn when this much audio waits for recognition
WRONG_LANGUAGE_LOGPROB = -0.35   # Kili line confidence below this = probably not English/Tamil (see _check_language)
MY_VOICE_ACCEPT = 0.35           # voice-print similarity to the enrolled user: "You" (98.9% of the user's lines,
MY_VOICE_REJECT = 0.20           # 0% of other people in benchmarks/voice_gate_eval.py); below REJECT: "Nearby"
VERIFY_MODEL = "large-v3-turbo"  # second pass (independent model with a strong language model)
VERIFY_THREADS = 6               # fewer CPU threads than live recognition, so live captions stay responsive
AUTOSAVE_EVERY_S = 10.0


def fmt_ts(sec):
    sec = int(sec)
    return f"{sec // 3600:02}:{sec % 3600 // 60:02}:{sec % 60:02}"


def model_dir(name):
    return MODELS_DIR / ("kili" if name == PARAKEET else f"whisper-{name}")


def model_label(name):
    return "Tamil + English (Parakeet)" if name == PARAKEET else f"Whisper {name}"


def make_model(name, d):
    return parakeet.ParakeetONNX(d) if name == PARAKEET else WhisperONNX(d)


def whisper_downloaded(d):
    return (d / "onnx" / "encoder_model_quantized.onnx").exists() and \
        (d / "onnx" / "decoder_model_merged_quantized.onnx").exists() and (d / "tokenizer.json").exists()


def ensure_model(name, emit):
    d = model_dir(name)
    if name == PARAKEET:
        if not parakeet.downloaded(d):
            emit({"type": "status", "state": "downloading",
                  "message": "Downloading the Tamil + English speech model (about 1 GB, one time)…"})
            parakeet.download(d)
        return d
    if whisper_downloaded(d):          # (v1.0 only checked the folder: a half download failed to load later)
        return d
    emit({"type": "status", "state": "downloading", "message": f"Downloading Whisper {name} model (one time)…"})
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_REPOS[name], local_dir=str(d), allow_patterns=[
        "onnx/encoder_model_quantized.onnx", "onnx/decoder_model_merged_quantized.onnx", "*.json"])
    return d


def meeting_languages(s):
    """Languages 'Auto' may choose from (Settings > Speech > meeting languages). English first."""
    langs = [c.strip() for c in str(s.get("languages", "en,ta")).split(",") if c.strip()]
    return langs or ["en", "ta"]


class Session:
    def __init__(self, emit, get_settings):
        self.emit = emit
        self.get_settings = get_settings
        self.model = None                 # main model (Settings > Speech model): Auto / Tamil / English
        self.preview_model = None
        self.vad = None
        self.model_name = None
        self.model_state = "loading"
        self.running = False
        self.meeting = None
        self.capture = None
        self._q = queue.Queue()
        self._t0 = 0.0
        self._lock = threading.Lock()
        self._engine_lock = threading.Lock()
        self._pending_bookmark = False
        self._dirty = False
        self.speaker_enc = None
        self.profiles = VoiceProfiles()
        self.tracker = None
        self._diarize = set()
        self._whisper = {}                # name -> WhisperONNX (lazy)
        self._indic = {}                  # lang -> IndicCTC (lazy)
        self._engine_errors = {}          # key -> message (never silently replaced by another engine)
        self._warned = set()
        self._eng_ready = threading.Event()
        self._eng_ready.set()
        self._reset_turns()
        threading.Thread(target=self._autosave_loop, daemon=True).start()
        threading.Thread(target=self._levels_loop, daemon=True).start()

    # ---------------------------------------------------------------- model
    def load_model(self, name=None):
        name = name or self.get_settings()["model"]
        if self.model is not None and name == self.model_name:
            return
        self.model_state = "loading"
        self.emit({"type": "status", "state": "loading", "message": f"Loading {model_label(name)}…"})
        try:
            # First start with a big model not downloaded yet: if Whisper small is already here, caption right away
            # with it (announced), download the better one in the background, then switch to it.
            if (name not in ("tiny", "base", "small") and not self._downloaded(name) and self.model is None
                    and self._downloaded(LIVE_PREVIEW_MODEL)):
                self.load_model(LIVE_PREVIEW_MODEL)
                self.emit({"type": "status", "state": "ready",
                           "message": f"Captions ready with Whisper small · downloading {model_label(name)} "
                                      f"(about 1 GB) in the background…"})
                d = ensure_model(name, lambda m: None)
                accurate = make_model(name, d)
                accurate.decode(accurate.encode(np.zeros(SAMPLE_RATE, dtype="float32")))
                with self._engine_lock:
                    self.preview_model = accurate if name in SMALL_MODELS else self.model
                    self.model, self.model_name = accurate, name
                self.emit({"type": "status", "state": "ready", "message": f"{model_label(name)} ready"})
                self.emit({"type": "toast", "message": "✨ Accurate speech model ready"})
                return
            d = ensure_model(name, self.emit)
            model = make_model(name, d)
            model.decode(model.encode(np.zeros(SAMPLE_RATE, dtype="float32")))   # warm-up
            preview = model
            if name not in SMALL_MODELS:
                self.emit({"type": "status", "state": "loading", "message": "Loading the live-preview model…"})
                preview = self._whisper_engine(LIVE_PREVIEW_MODEL)
            with self._engine_lock:
                self.model, self.model_name, self.preview_model = model, name, preview
            if self.vad is None:
                try:
                    self.vad = SileroVAD()
                except Exception as e:
                    self.emit({"type": "warning", "message": f"Voice detector unavailable: {e}"})
            if self.speaker_enc is None:
                try:
                    self.speaker_enc = SpeakerEncoder()
                except Exception as e:
                    self.emit({"type": "warning", "message": f"Speaker names unavailable: {e}"})
            self.model_state = "ready"
            self.emit({"type": "status", "state": "ready", "message": f"{model_label(name)} ready"})
        except Exception as e:
            self.model_state = "error"
            self.emit({"type": "status", "state": "error", "message": f"Model failed to load: {e}"})

    @staticmethod
    def _downloaded(name):
        d = model_dir(name)
        if name == PARAKEET:
            return parakeet.downloaded(d)
        return whisper_downloaded(d)

    def _whisper_engine(self, name):
        if name == self.model_name and isinstance(self.model, WhisperONNX):
            return self.model
        if name not in self._whisper:
            self._whisper[name] = WhisperONNX(ensure_model(name, self.emit))
        return self._whisper[name]

    def _indic_engine(self, lang):
        if lang not in self._indic:
            root = MODELS_DIR / "indic"
            if not indic.downloaded(root, lang):
                self.emit({"type": "status", "state": "downloading",
                           "message": f"Downloading the {LANG_NAMES.get(lang, lang)} speech model (137 MB, one time)…"})
                indic.download(root, lang)
            self._indic[lang] = indic.IndicCTC(root, lang)
        return self._indic[lang]

    def _kili_engine(self):
        if isinstance(self.model, parakeet.ParakeetONNX):
            return self.model
        if "kili" not in self._whisper:                  # main model is a Whisper: load Kili for Tamil + English
            self._whisper["kili"] = parakeet.ParakeetONNX(ensure_model(PARAKEET, self.emit))
        return self._whisper["kili"]

    def _engine_for(self, lang):
        """(key, engine) that recognises `lang`, loading it if needed; (key, None) if it failed to load."""
        main_is_kili = isinstance(self.model, parakeet.ParakeetONNX)
        if lang in KILI_LANGS or lang is None:
            key = "kili" if main_is_kili or lang == "ta" else f"whisper-{self.model_name}"
        elif lang in indic.LANGS:
            key = f"indic-{lang}"
        else:
            key = f"whisper-{OTHER_LANGS_MODEL}"
        if key in self._engine_errors:
            return key, None
        try:
            with self._engine_lock:
                if key == "kili":
                    return key, self._kili_engine()
                if key.startswith("indic-"):
                    return key, self._indic_engine(lang)
                if key == f"whisper-{self.model_name}" and self.model is not None:
                    return key, self.model
                return key, self._whisper_engine(key[len("whisper-"):])
        except Exception as e:
            self._engine_errors[key] = str(e)
            self.emit({"type": "status", "state": "error",
                       "message": f"Speech model for {LANG_NAMES.get(lang, lang or 'this language')} failed to load: {e}"})
            return key, None

    def _prepare_engine(self, lang):
        """Load the engines this meeting needs before the first utterance (in the background)."""
        self._eng_ready = threading.Event()
        s = self.get_settings()
        if lang == "auto":
            need = meeting_languages(s)
            needs_lid = not set(need) <= KILI_LANGS
        elif lang == "any":
            need, needs_lid = ["xx"], False
        else:
            need, needs_lid = [lang], False

        def load():
            try:
                for l in need:
                    self._engine_for(l if l != "xx" else "xx")
                if needs_lid:
                    try:
                        with self._engine_lock:
                            self._whisper_engine(LID_MODEL)
                    except Exception as e:
                        self._engine_errors["lid"] = str(e)
                        self.emit({"type": "warning", "message": f"Language detection unavailable: {e}"})
                if lang != "auto" or needs_lid:
                    self.emit({"type": "status", "state": "ready", "message": "Captions ready · " + (
                        ", ".join(LANG_NAMES.get(l, l) for l in need) if lang == "auto"
                        else LANG_NAMES.get(lang, "any language"))})
            finally:
                self._eng_ready.set()
        threading.Thread(target=load, daemon=True, name="engines").start()

    # ---------------------------------------------------------------- control
    def clock(self):
        return time.time() - self._t0

    def start(self, platform=None, title=None):
        if self.running:
            return {"ok": False, "error": "Already running"}
        if self.model_state != "ready":
            return {"ok": False, "error": "Speech model is still loading. Try again in a few seconds."}
        s = self.get_settings()
        sources = {"both": ["system", "mic"], "system": ["system"], "mic": ["mic"]}[s["source"]]
        now = datetime.now()
        self.meeting = {
            "id": now.strftime("%Y%m%d-%H%M%S"),
            "title": title or (f"{platform} meeting" if platform else "Meeting") + now.strftime(" · %d %b %Y, %I:%M %p"),
            "started_at": now.isoformat(timespec="seconds"),
            "platform": platform,
            "settings": {k: s.get(k) for k in ("model", "language", "languages", "source", "translate")},
            "duration": "00:00:00",
            "lines": [],
            "speakers": {},
            "summary": None,
        }
        # Speaker names for meeting audio; for the mic too when it's an in-room meeting (mic only)
        self.tracker = None
        self._diarize = set()
        if s.get("speaker_names", True) and self.speaker_enc is not None:
            self.tracker = SpeakerTracker(self.speaker_enc, self.profiles if s.get("remember_voices", True)
                                          else VoiceProfiles.empty())
            self._diarize = {"mic"} if s["source"] == "mic" else {"system"}
        self._q = queue.Queue()
        self._pending_bookmark = False
        self._last_sid = {}
        self._warned = set()
        self._lang_low = []                # wrong-language counter starts fresh for every meeting
        self._reset_turns()
        self._prepare_engine(s["language"])
        self._t0 = time.time()
        vad_factory = self.vad.stream if self.vad is not None else None
        taps, self._writers, self._proc = {}, [], {}
        if s.get("save_audio"):                           # opt-in: audio of each source, kept on this PC
            rec_dir = DATA_DIR / "recordings"
            for src in sources:
                w = WavWriter(rec_dir / f"{self.meeting['id']}_{src}.wav")          # raw, continuous
                self._writers.append(w)
                taps[src] = [w.write]
                p = WavWriter(rec_dir / f"{self.meeting['id']}_{src}_processed.wav")  # what the model received
                self._writers.append(p)
                self._proc[src] = {"writer": p, "pos": 0.0, "index": []}
            self.meeting["recordings"] = [w.path.name for w in self._writers]
        # chosen devices (Settings > Audio sources); '' = Windows default
        devices, errors = {"mic": s.get("mic_device") or None, "system": s.get("speaker_device") or None}, []
        if "system" in sources and s.get("system_audio", "all") == "apps":
            try:                                          # only the meeting apps' sound (Windows 10 2004+)
                import process_loopback
                devices["system"] = process_loopback.AppsLoopback(s.get("meeting_apps") or None)
            except Exception as e:
                errors.append(f"system: app-only capture unavailable, using all system sound ({e})")
        self.capture = AudioCapture(sources, self._on_utterance, self.clock, vad_factory, taps, devices)
        errors += self.capture.start()
        # which devices are really in use (shown on the Live tab, saved with the meeting)
        self.meeting["devices"] = self.capture.devices() if hasattr(self.capture, "devices") else {}
        for src, d in self.meeting["devices"].items():
            if d.get("warning"):
                errors.append(f"{src}: {d['warning']}")
        self.running = True
        self._worker_done = threading.Event()
        threading.Thread(target=self._worker, daemon=True, name="transcriber").start()
        self._save()
        self.emit({"type": "started", "meeting": self._meta(), "devices": self.meeting["devices"]})
        for e in errors:
            self.emit({"type": "warning", "message": f"Audio source: {e}"})
        return {"ok": True, "id": self.meeting["id"], "warnings": errors}

    def stop(self):
        if not self.running:
            return {"ok": False, "error": "Not running"}
        self.capture.stop()
        for w in getattr(self, "_writers", []):
            w.close()
        if getattr(self, "_proc", None):                 # index: where each processed utterance is
            idx = {src: p["index"] for src, p in self._proc.items()}
            (DATA_DIR / "recordings" / f"{self.meeting['id']}_processed_index.json").write_text(
                json.dumps(idx, indent=1), encoding="utf-8")
        if hasattr(self.capture, "devices"):           # final dropout counts per source, kept with the meeting
            self.meeting["devices"] = self.capture.devices()
            for src, d in self.meeting["devices"].items():
                if d.get("dropouts"):
                    self.meeting.setdefault("source_stats", {})[f"dropouts_{src}"] = d["dropouts"]
        self.running = False
        self._q.put(None)                 # worker finishes every waiting utterance, then exits
        self._worker_done.wait(timeout=120)
        try:
            self.flush_turns()            # any line still waiting for its final recognition
            self.drain_verification()     # and the second-pass checks of the last lines
        except Exception:
            pass
        self.meeting["duration"] = fmt_ts(self.clock())
        self.meeting["ended_at"] = datetime.now().isoformat(timespec="seconds")
        self._save()
        self.emit({"type": "stopped", "meeting": self._meta()})
        return {"ok": True, "id": self.meeting["id"]}

    def bookmark(self, note=""):
        if not self.running:
            return {"ok": False, "error": "Not running"}
        with self._lock:
            caps = [l for l in self.meeting["lines"] if l["type"] == "caption"]
            if caps and self.clock() - caps[-1]["t"] < 20:
                caps[-1]["bookmarked"] = True
                if note:
                    caps[-1]["note"] = note
                self._dirty = True
                self.emit({"type": "line_update", "line": caps[-1]})
            else:
                self._pending_bookmark = True
        self.emit({"type": "bookmark", "ts": fmt_ts(self.clock())})
        return {"ok": True}

    def state(self):
        return {
            "running": self.running,
            "model_state": self.model_state,
            "model": self.model_name,
            "elapsed": self.clock() if self.running else 0,
            "meeting": self.meeting if self.running else None,
        }

    # ---------------------------------------------------------------- pipeline
    def _reset_turns(self):
        self._src = {}                    # source -> {"lang", "pending_lang", "open": {...} or None, "partial_t"}

    def _src_state(self, source):
        return self._src.setdefault(source, {"lang": None, "pending_lang": None, "open": None, "partial_t": 0.0})

    def _on_utterance(self, source, audio, t_start, t_end=None, speech_s=None):
        self._q.put((source, audio, t_start, t_end if t_end is not None else self.clock()))

    def _worker(self):
        stop = False
        try:
            while not stop:
                try:
                    item = self._q.get(timeout=0.15)
                except queue.Empty:
                    if self.running and self._eng_ready.is_set():
                        try:
                            self._maybe_partial()
                        except Exception as e:
                            self._warn_once("partial", f"Live preview error: {e}")
                    continue
                batch = [item]
                while True:                              # everything already waiting, in order
                    try:
                        batch.append(self._q.get_nowait())
                    except queue.Empty:
                        break
                if None in batch:
                    stop = True
                    batch = [b for b in batch if b is not None]
                backlog = sum(len(b[1]) for b in batch) / SAMPLE_RATE
                if backlog > BACKLOG_WARN_S:
                    self._warn_once("backlog", f"Captions are {backlog:.0f} s behind: this PC is busy or the "
                                               f"speech model is too slow. Settings > Speech model: choose a faster one.")
                self._eng_ready.wait()                   # engines for this language may still be loading
                for k, it in enumerate(batch):
                    # more audio from the same source already waiting: just extend the line now and recognise
                    # once with everything (no re-recognition of every intermediate piece when behind)
                    defer = any(b[0] == it[0] for b in batch[k + 1:])
                    try:
                        self.process_utterance(*it, defer=defer)
                    except Exception as e:               # one bad utterance must not stop the captions
                        self._warn_once(f"err:{type(e).__name__}", f"Caption error (continuing): {e}")
        finally:
            self._worker_done.set()

    # --- recognition ----------------------------------------------------------------
    def recognize(self, audio, source="system", preview=False):
        """One piece of audio -> result dict (text, language, engine, confidence, words...).
        text is "" when the engine's own checks say it is not speech ("dropped" says why)."""
        s = self.get_settings()
        st = self._src_state(source)
        lang = self._route(audio, st, s, preview)
        key, eng = self._engine_for(lang)
        if eng is None:
            self._warn_once(f"noeng:{key}", f"No speech model for {LANG_NAMES.get(lang, lang)}: captions in this "
                                            f"language are paused ({self._engine_errors.get(key, '')})")
            return {"text": "", "dropped": "no_engine", "engine": key, "language": lang}
        words = parse_custom_words(s.get("custom_words", ""))
        enc = eng.encode(audio)
        if isinstance(eng, parakeet.ParakeetONNX):
            res = eng.decode(enc, hotwords=words)
        elif isinstance(eng, indic.IndicCTC):
            res = eng.decode(enc)
        else:
            wl = None if lang in (None, "xx") else lang
            allowed = None if s["language"] == "any" else meeting_languages(s)
            res = eng.decode(enc, language=wl, prompt=", ".join(words), allowed=allowed)
        res["engine"] = key
        if isinstance(eng, parakeet.ParakeetONNX) and s.get("numbers_as_digits", True):
            shown = numbers_to_digits(res["text"])        # "four point five percent" -> "4.5%"
            if shown != res["text"]:
                res.setdefault("raw_text", res["text"])   # the model's own words stay available
                res["text"] = shown
        junk = self._junk_reason(res, eng)
        if junk:
            return {**res, "text": "", "dropped": junk}
        if not preview:
            self._learn_language(st, res, s)
        return res

    def _route(self, audio, st, s, preview=False):
        """Language this audio is recognised as (None = the main model decides itself)."""
        choice = s["language"]
        if choice == "any":
            return "xx"                                   # Whisper turbo, unrestricted detection
        if choice != "auto":
            return choice
        langs = meeting_languages(s)
        if set(langs) <= KILI_LANGS:
            return "ta" if "ta" in langs else "en"        # Kili: English, Tamil and mixed speech, no guessing
        if preview or len(audio) / SAMPLE_RATE < LID_MIN_S or "lid" in self._engine_errors:
            return st["lang"] or langs[0]                 # too short to identify reliably: keep the current one
        with self._engine_lock:
            lid = self._whisper_engine(LID_MODEL)
        code, p = lid.detect_language(lid.encode(audio), langs)
        if st["lang"] is None or code == st["lang"] or p >= LID_SWITCH_PROB or st["pending_lang"] == code:
            st["lang"], st["pending_lang"] = code, None
        else:
            st["pending_lang"] = code                     # one uncertain vote: wait for a second one
        return st["lang"]

    @staticmethod
    def _learn_language(st, res, s):
        if s["language"] == "auto" and set(meeting_languages(s)) <= KILI_LANGS:
            st["lang"] = res.get("language")

    @staticmethod
    def _junk_reason(res, eng):
        """Each engine's own non-speech check. (v1.0 applied Whisper's hallucination list to every engine, which
        deleted real replies like 'Thank you.' from Parakeet.)"""
        text = (res.get("text") or "").strip()
        if not text or not re.search(r"\w", text):
            return "empty"
        if isinstance(eng, WhisperONNX):
            return "whisper_junk" if WhisperONNX.is_junk(res) else None
        if res.get("avg_logprob", 0.0) < -1.6 and len(text.split()) <= 2:
            return "low_confidence"
        return None

    # --- caption lines -----------------------------------------------------------------
    @staticmethod
    def _level(audio):
        """Bring an utterance's speech to a common loudness before it is joined with others into one line.
        The models normalise loudness over the whole input, so a quiet sentence joined to a loud one was
        squashed (measured: quiet speakers lost words only when joined, not when recognised alone)."""
        n = len(audio) // 512
        if n < 2:
            return audio
        rms = np.sqrt(np.mean(audio[: n * 512].reshape(n, 512) ** 2, axis=1))
        loud = np.sort(rms)[n // 2:]                       # the louder half of the blocks = the speech
        level = float(np.sqrt(np.mean(loud ** 2))) + 1e-9
        gain = float(np.clip(LEVEL_TARGET / level, 0.1, 30.0))
        return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)

    def process_utterance(self, source, audio, t_start, t_end, speech_s=None, defer=False):
        """A finished utterance: continue the open line of this source/speaker, or start a new one.
        defer: more audio of this source is waiting, so a joined line is only extended (recognised later)."""
        s = self.get_settings()
        st = self._src_state(source)
        raw = audio
        flags = {}
        if source == "mic":
            # 1. the microphone hearing the meeting audio from the speakers (duplicate remote speech)?
            echo = self._echo_score(raw, t_start, t_end)
            if echo is not None and echo >= ECHO_DROP:
                self._count("echo_dropped")
                self.emit({"type": "partial_clear", "source": source})
                return
            if echo is not None and echo >= ECHO_THRESHOLD:
                flags["echo"] = round(echo, 2)
            # 2. the enrolled user, or a nearby person?
            gate = self._voice_gate(raw, s)
            if gate is not None:
                who, sim = gate
                flags["voice_match"] = round(sim, 2)
                if who == "nearby":
                    self._count("nearby")
                    if s.get("nearby_voices", "label") == "hide":
                        self.emit({"type": "partial_clear", "source": source})
                        return
                    flags["nearby"] = True
                elif who == "uncertain":
                    flags["overlap"] = True              # other voices at the same time: treat words with care
        if source == "mic" and s.get("mic_enhance"):      # optional: GTCRN against people talking nearby
            try:
                if getattr(self, "_gtcrn", None) is None:
                    import enhance
                    self._gtcrn = enhance.GTCRN()
                audio = self._gtcrn(audio)
                flags["enhanced"] = True
            except Exception as e:
                self._warn_once("enhance", f"Microphone enhancement unavailable: {e}")
        audio = self._level(audio)
        self._save_processed(source, audio, t_start, t_end, flags)
        sid = self._speaker_for(source, audio)
        if source == "mic" and "voice_match" in flags:
            sid = "nearby" if flags.get("nearby") else "you"
        op = st["open"]
        joinable = (op is not None and t_start - op["t_end"] <= TURN_GAP_S
                    and (sid is None or op["sid"] is None or sid == op["sid"])
                    and (len(op["audio"]) + len(audio)) / SAMPLE_RATE <= TURN_MAX_S
                    and op["line"] in self.meeting["lines"])
        if joinable:
            gap_s = min(max(t_start - op["t_end"], 0.0), MAX_JOIN_SILENCE_S)
            gap = np.zeros(int(gap_s * SAMPLE_RATE), np.float32)
            joined = np.concatenate([op["audio"], gap, audio])
            pieces = op["pieces"] + [(len(op["audio"]) + len(gap), t_start, len(audio))]
            op.update(audio=joined, t_end=t_end, pieces=pieces, sid=op["sid"] or sid)
            if defer:
                op["stale"] = True
                return
            op["stale"] = False
            res = self.recognize(joined, source)
            if not res["text"]:
                return                                   # nothing new understood: keep the line as it was
            op["kres"] = res
            op["line"].update(flags)
            self._update_line(op, res, t_end, s)
            return
        if op is not None and op.get("stale"):           # a deferred line still needs its final recognition
            self._refresh(op)
        if op is not None:
            self._queue_verification(op)                 # the previous line is finished: second pass if needed
            st["open"] = None
        res = self.recognize(audio, source)
        if not res["text"]:
            self.emit({"type": "partial_clear", "source": source})
            return
        # same words on both sources: no longer dropped here (that check only saw meeting-audio lines that already
        # existed); the line is kept and marked by _check_duplicates, whichever source finishes first
        line = self._new_line(source, sid, res, t_start, t_end, s, flags)
        st["open"] = {"line": line, "audio": audio, "t_end": t_end, "sid": sid,
                      "pieces": [(0, t_start, len(audio))], "kres": res}

    def _refresh(self, op):
        op["stale"] = False
        res = self.recognize(op["audio"], op["line"]["source"])
        if res["text"]:
            op["kres"] = res
            self._update_line(op, res, op["t_end"], self.get_settings())

    def flush_turns(self):
        for st in self._src.values():
            if st["open"] is not None and st["open"].get("stale"):
                self._refresh(st["open"])
            if st["open"] is not None:
                self._queue_verification(st["open"])
            st["open"] = None

    # --- second pass (verify.py): only finished English Parakeet lines with uncertain words -------------------
    verify_sync = False                   # file / benchmark mode: run inline instead of in the background

    def _queue_verification(self, op):
        line = op["line"]
        s = self.get_settings()
        if not s.get("verify", True) or line.get("engine") != "kili" or line.get("language") != "en" \
                or line.get("language_name") == "Tamil + English" or not op.get("kres"):
            return
        if not any(len(w) > 3 and w[3] < verify.CONF_TAU for w in op["kres"].get("words") or []):
            return                                       # nothing uncertain: no second pass
        idx = self.meeting["lines"].index(line) if line in self.meeting["lines"] else -1
        prev = [l["text"] for l in self.meeting["lines"][max(0, idx - 3):idx] if l.get("type") == "caption"]
        context = ". ".join(x for x in [s.get("meeting_topic", "").strip(), s.get("custom_words", "").strip()] if x)
        context = (context + ". " if context else "") + " ".join(prev)
        job = (line, op["audio"], op["kres"], context[-600:], op["pieces"])
        if self.verify_sync:
            self._run_verification(*job)
            return
        if not hasattr(self, "_vq"):
            self._vq = queue.Queue()
            threading.Thread(target=self._verify_worker, daemon=True, name="verify").start()
        self._vq.put(job)

    def _verifier(self):
        if getattr(self, "_ver", None) is None:
            with self._engine_lock:
                kili = self._kili_engine()
                if not self._downloaded(VERIFY_MODEL):
                    raise RuntimeError(f"Whisper {VERIFY_MODEL} not downloaded")
                w = WhisperONNX(model_dir(VERIFY_MODEL), threads=VERIFY_THREADS)
            self._ver = verify.Verifier(kili, w)
        return self._ver

    def _verify_worker(self):
        while True:
            job = self._vq.get()
            try:
                self._run_verification(*job)
            except Exception as e:
                self._warn_once("verify", f"Second-pass check unavailable: {e}")
            finally:
                self._vq.task_done()

    def drain_verification(self, timeout=60.0):
        """Wait (bounded) until queued second-pass checks are finished, e.g. before saving at Stop."""
        if hasattr(self, "_vq"):
            done = threading.Event()
            threading.Thread(target=lambda: (self._vq.join(), done.set()), daemon=True).start()
            done.wait(timeout)

    def _run_verification(self, line, audio, kres, context, pieces):
        v = self._verifier()
        t0 = time.time()
        r = v.verify(audio, kres, context=context)
        line["verified"] = True
        line["verify_seconds"] = round(time.time() - t0, 2)
        if not r or not r["corrections"]:
            self._dirty = True
            return
        s = self.get_settings()
        text = apply_spelling(r["text"], parse_custom_words(s.get("custom_words", "")))
        if s.get("numbers_as_digits", True):
            text = numbers_to_digits(text)
        with self._lock:
            line.setdefault("raw_text", line["text"])
            line["first_pass"] = line["text"]           # what was shown first (kept, never lost)
            line["text"] = text
            line["corrections"] = r["corrections"]
            line["updated_at"] = round(self.clock(), 2)
            self._dirty = True
        self.emit({"type": "line_update", "line": line})
        self._check_duplicates(line)

    def _speaker_for(self, source, audio):
        if source not in self._diarize or not self.tracker:
            return None
        try:
            sid = self.tracker.assign(audio)
            for src, dst in self.tracker.consolidate():      # e.g. S3 turned out to be S2
                with self._lock:
                    self._relabel(self.meeting, src, dst)
                self._last_sid = {k: (dst if v == src else v) for k, v in self._last_sid.items()}
                for st in self._src.values():
                    if st["open"] and st["open"]["sid"] == src:
                        st["open"]["sid"] = dst
                if sid == src:
                    sid = dst
            return sid
        except Exception:
            return None

    def _who(self, source, sid):
        if sid == "you":
            return "you", "You"
        if sid == "nearby":
            return "nearby", "Nearby voice"
        if sid and self.tracker:
            self._last_sid[source] = sid
            return sid, self.tracker.name(sid)
        if source in self._diarize and self._last_sid.get(source) and self.tracker:
            last = self._last_sid[source]
            return last, self.tracker.name(last)
        # not identified: say where the sound came from, never "You" (older meetings stored ("you", "You") here;
        # transcript_view.display_who shows those as "Microphone" too)
        return ("mic", MIC_LABEL) if source == "mic" else ("others", MEETING_LABEL)

    @staticmethod
    def _abs_words(res, pieces):
        """Word times relative to the recognised audio -> meeting time (pieces: [(sample offset, start time, len)])."""
        out = []
        for w, a, b, *rest in res.get("words") or []:
            off = a * SAMPLE_RATE
            base = pieces[0]
            for p in pieces:
                if p[0] <= off:
                    base = p
            shift = base[1] - base[0] / SAMPLE_RATE
            out.append([w, round(a + shift, 2), round(b + shift, 2), *rest])
        return out

    def _fill(self, line, res, pieces, s):
        line["text"] = res["text"]
        line["language"] = res["language"] or line.get("language")
        line["language_name"] = ("Tamil + English" if res.get("mixed")
                                 else LANG_NAMES.get(line["language"], line["language"]))
        line["engine"] = res.get("engine")
        if res.get("raw_text") and res["raw_text"] != res["text"]:
            line["raw_text"] = res["raw_text"]            # the model's own output before custom-word spelling
        else:
            line.pop("raw_text", None)
        if res.get("avg_logprob") is not None:
            line["confidence"] = round(float(np.exp(res["avg_logprob"])), 3)
        words = self._abs_words(res, pieces)
        if words:
            line["words"] = words
        if s.get("translate") and line["language"] != "en":
            tr = self._translate(line, res)
            if tr:
                line["translation"] = tr

    def _check_language(self, line, res, count=True):
        """Speech in a language the active model does not know gives consistently low confidence (measured: Hindi
        through the English/Tamil model: avg log-prob -0.39 to -0.99, median -0.66; real English / Tamil: median
        -0.02 to -0.05, worst clip -0.47). 3 of the last 4 lines below the limit -> one warning + a mark on those
        lines. Captions are not changed."""
        if res.get("engine") != "kili" or res.get("avg_logprob") is None:
            return
        low = res["avg_logprob"] < WRONG_LANGUAGE_LOGPROB
        if low:
            line["language_doubt"] = True
        else:
            line.pop("language_doubt", None)
        if not count:
            return
        recent = self.__dict__.setdefault("_lang_low", [])
        recent.append(low)
        del recent[:-4]
        if sum(recent) >= 3:
            self._warn_once("wrong_language",
                            "This doesn't sound like English or Tamil. If people are speaking another language, add it "
                            "in Settings > Meeting languages (or choose it in the language box).")

    def _new_line(self, source, sid, res, t_start, t_end, s, flags=None):
        speaker, who = self._who(source, sid)
        line = {"type": "caption", "id": len(self.meeting["lines"]), "t": round(t_start, 2),
                "t_end": round(t_end, 2), "ts": fmt_ts(t_start), "source": source, "speaker": speaker,
                "who": who, "bookmarked": False,
                "shown_at": round(self.clock(), 2)}        # caption latency = shown_at - t_end (measured, live)
        line.update(flags or {})                           # echo / nearby / overlap evidence (never hidden silently)
        self._fill(line, res, [(0, t_start, 0)], s)
        self._check_language(line, res)
        hits = self._alert_hits(line["text"] + " " + line.get("translation", ""), s.get("alert_keywords", ""))
        if hits:
            line["alerts"] = hits
        with self._lock:
            if self._pending_bookmark:
                line["bookmarked"], self._pending_bookmark = True, False
            line["id"] = len(self.meeting["lines"])
            self.meeting["lines"].append(line)
            self._dirty = True
            relabel = self._sync_speakers_locked() if self.tracker else None
        self.emit({"type": "partial_clear", "source": source})
        self.emit({"type": "caption", "line": line})
        if relabel is not None:
            self.emit(relabel)
        if hits:
            self.emit({"type": "alert", "keywords": hits, "line": line})
        self._check_duplicates(line)
        return line

    def _update_line(self, op, res, t_end, s):
        line = op["line"]
        before = set(line.get("alerts") or [])
        with self._lock:
            self._fill(line, res, op["pieces"], s)
            self._check_language(line, res, count=False)    # the grown sentence decides its own mark
            line["t_end"] = round(t_end, 2)
            line["updated_at"] = round(self.clock(), 2)
            hits = self._alert_hits(line["text"] + " " + line.get("translation", ""), s.get("alert_keywords", ""))
            if hits:
                line["alerts"] = hits
            self._dirty = True
            relabel = self._sync_speakers_locked() if self.tracker else None
        self.emit({"type": "partial_clear", "source": line["source"]})
        self.emit({"type": "line_update", "line": line})
        if relabel is not None:
            self.emit(relabel)
        new_hits = [h for h in (line.get("alerts") or []) if h not in before]
        if new_hits:
            self.emit({"type": "alert", "keywords": new_hits, "line": line})
        self._check_duplicates(line)

    def _translate(self, line, res):
        """Optional English translation (Whisper small: Parakeet / IndicConformer only transcribe). The original
        text is never replaced; the translation is shown under it."""
        try:
            with self._engine_lock:
                tr = self._whisper_engine(LIVE_PREVIEW_MODEL)
            op = self._src_state(line["source"])["open"]
            audio = op["audio"] if op and op["line"] is line else None
            if audio is None:
                return None
            return tr.decode(tr.encode(audio), language=line["language"], task="translate")["text"]
        except Exception as e:
            self._warn_once("translate", f"Translation unavailable: {e}")
            return None

    def _warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            self.emit({"type": "warning", "message": message})

    # --- live preview --------------------------------------------------------------------
    def _maybe_partial(self):
        if not self.capture or not self._q.empty():
            return                                       # finished utterances first: preview never delays them
        for st_stream in self.capture.streams:
            audio, t0 = st_stream.current_audio()
            if audio is None or len(audio) < PARTIAL_MIN_S * SAMPLE_RATE:
                continue
            st = self._src_state(st_stream.source)
            key, eng = self._engine_for(self._route(audio, st, self.get_settings(), preview=True))
            fast = isinstance(eng, (parakeet.ParakeetONNX, indic.IndicCTC))
            if time.time() - st["partial_t"] < (PARTIAL_EVERY_FAST_S if fast else PARTIAL_EVERY_S):
                continue
            st["partial_t"] = time.time()
            if not fast and isinstance(self.preview_model, WhisperONNX):
                eng = self.preview_model                 # large Whisper: preview with the small one
            if eng is None:
                continue
            res = eng.decode(eng.encode(audio)) if not isinstance(eng, WhisperONNX) else \
                eng.decode(eng.encode(audio), language=st["lang"] if st["lang"] not in (None, "xx") else None)
            if res.get("text") and st_stream.in_speech and not self._junk_reason(res, eng):
                self.emit({"type": "partial", "source": st_stream.source, "who": WHO[st_stream.source],
                           "text": res["text"], "language": res.get("language")})
            return                                       # one preview per idle tick keeps the CPU free

    DUP_RECENT_LINES = 80                 # duplicates are looked for among this many latest lines

    def _check_duplicates(self, line):
        """A line was created or changed: (re)mark microphone / meeting-audio copies of the same speech (dedupe.py).
        Runs for either source, so it no longer matters which one finished recognition first. Lines are never
        removed; changed marks are sent as line_update."""
        s = self.get_settings()
        if not s.get("duplicate_detection", True) or line.get("source") not in ("mic", "system"):
            return
        p = dedupe.params(s.get("duplicate_params"))
        with self._lock:
            recent = [l for l in self.meeting["lines"][-self.DUP_RECENT_LINES:] if l.get("type") == "caption"]
            if line.get("source") == "mic":
                mics = [line]
            else:
                mics = [l for l in recent if l.get("source") == "mic" and dedupe.near(l, line, p)]
            changed = []
            for mic in mics:
                near = [l for l in recent if l.get("source") == "system" and dedupe.near(mic, l, p)]
                for l in dedupe.link(mic, near, p):
                    if not any(l is c for c in changed):
                        changed.append(l)
            if changed:
                self._dirty = True
        for l in changed:
            self.emit({"type": "line_update", "line": l})

    def _echo_score(self, raw, t0, t1):
        """Spectral-shape match between this mic utterance and the meeting audio played at the same time."""
        sys_stream = self.capture.stream("system") if self.capture is not None and hasattr(self.capture, "stream") \
            else None
        if sys_stream is None:
            return None
        seg = sys_stream.audio_between(t0, t1)
        if seg is None or len(seg) < SAMPLE_RATE // 2:
            return None
        n = min(len(seg), len(raw))
        return echo_score(raw[:n], seg[:n])[0]

    def _voice_gate(self, raw, s):
        """('you' | 'uncertain' | 'nearby', similarity) when a voice is enrolled and the gate is on, else None."""
        if s.get("nearby_voices", "label") == "off" or self.speaker_enc is None:
            return None
        me = self.profiles.my_voice() if hasattr(self.profiles, "my_voice") else None
        if me is None or len(raw) < SAMPLE_RATE * 0.8:
            return None                                  # too short to judge: treat as before
        try:
            sim = float(np.dot(me, self.speaker_enc.embed(raw)))
        except Exception:
            return None
        if sim >= MY_VOICE_ACCEPT:
            return "you", sim
        if sim >= MY_VOICE_REJECT:
            return "uncertain", sim
        return "nearby", sim

    def _save_processed(self, source, audio, t_start, t_end, flags):
        """Recording on: append the exact audio given to the recogniser (levelled / enhanced) + an index entry
        (offset in the processed file -> meeting time), followed by 0.3 s of silence."""
        p = getattr(self, "_proc", {}).get(source)
        if not p:
            return
        try:
            p["writer"].write(audio)
            p["writer"].write(np.zeros(int(0.3 * SAMPLE_RATE), np.float32))
            p["index"].append({"offset_s": round(p["pos"], 2), "seconds": round(len(audio) / SAMPLE_RATE, 2),
                               "meeting_t_start": round(t_start, 2), "meeting_t_end": round(t_end, 2),
                               "enhanced": bool(flags.get("enhanced"))})
            p["pos"] += len(audio) / SAMPLE_RATE + 0.3
        except Exception as e:
            self._warn_once("save_processed", f"Could not save processed audio: {e}")

    def _count(self, key):
        if self.meeting is not None:
            st = self.meeting.setdefault("source_stats", {})
            st[key] = st.get(key, 0) + 1

    # ---------------------------------------------------------------- speakers
    def _sync_speakers_locked(self):
        """Copy tracker state into the meeting. If names changed (e.g. a remembered voice was recognised
        mid-meeting), relabel old lines and return a 'speakers' event."""
        new = self.tracker.export()
        old = self.meeting.get("speakers") or {}
        self.meeting["speakers"] = new
        changed = set(new) != set(old) or any(old[s]["name"] != new[s]["name"] for s in new if s in old)
        if not changed:
            return None
        for l in self.meeting["lines"]:
            if l.get("speaker") in new:
                l["who"] = new[l["speaker"]]["name"]
        return self._speakers_event(self.meeting)

    @staticmethod
    def public_speakers(m):
        """Speaker list for the UI: names, line counts, talk time (no voice data)."""
        out = {}
        for sid, s in (m.get("speakers") or {}).items():
            out[sid] = {"name": s["name"], "known": s.get("known", False), "lines": 0, "seconds": 0.0}
        for l in m["lines"]:
            if l.get("type") != "caption":
                continue
            sid = l.get("speaker") or ("you" if l.get("source") == "mic" else "others")
            sp = out.setdefault(sid, {"name": display_who(l), "known": True, "lines": 0, "seconds": 0.0})
            sp["lines"] += 1
            sp["seconds"] += max(0.0, (l.get("t_end") or l["t"]) - l["t"])
        return {k: v for k, v in out.items() if v["lines"]}

    def _speakers_event(self, m):
        return {"type": "speakers", "meeting_id": m["id"], "speakers": self.public_speakers(m),
                "lines": [{"id": l["id"], "speaker": l.get("speaker"), "who": l["who"]}
                          for l in m["lines"] if l.get("type") == "caption"]}

    def speaker_op(self, mid, op, args, load, store):
        """op: rename {sid, name, remember} | merge {src, dst} | move {line_id, sid ('new' for a new speaker)}"""
        live = self.running and self.meeting and self.meeting["id"] == mid
        m = self.meeting if live else load(mid)
        tracker = self.tracker if (live and self.tracker) else SpeakerTracker(None, self.profiles, m.get("speakers"))
        with self._lock:
            spk = tracker.export()
            if op == "rename":
                sid, name = args["sid"], str(args.get("name", "")).strip()[:60]
                if not name or sid not in spk:
                    raise ValueError("Unknown speaker or empty name")
                twin = next((k for k, v in spk.items() if v["name"].lower() == name.lower() and k != sid), None)
                if twin:                                  # same name as another speaker -> they're one person
                    tracker.merge(sid, twin)
                    self._relabel(m, sid, twin)
                    sid = twin
                tracker.rename(sid, name)
                if args.get("remember", True) and self.get_settings().get("remember_voices", True):
                    s = tracker.export()[sid]
                    if s.get("emb"):
                        self.profiles.remember(name, s["emb"], s["n"])
            elif op == "merge":
                src, dst = args["src"], args["dst"]
                if src not in spk or dst not in spk or src == dst:
                    raise ValueError("Unknown speaker")
                tracker.merge(src, dst)
                self._relabel(m, src, dst)
            elif op == "move":
                line = next((l for l in m["lines"] if l.get("id") == int(args["line_id"])), None)
                if not line:
                    raise ValueError("Unknown line")
                sid = tracker.new_speaker() if args["sid"] == "new" else args["sid"]
                if sid not in tracker.export():
                    raise ValueError("Unknown speaker")
                line["speaker"] = sid
            else:
                raise ValueError("Unknown operation")
            new = tracker.export()
            m["speakers"] = new
            for l in m["lines"]:
                if l.get("speaker") in new:
                    l["who"] = new[l["speaker"]]["name"]
            if live:
                self._dirty = True
        if not live:
            store(m)
        ev = self._speakers_event(m)
        self.emit(ev)
        return ev

    @staticmethod
    def _relabel(m, src, dst):
        for l in m["lines"]:
            if l.get("speaker") == src:
                l["speaker"] = dst

    @staticmethod
    def _alert_hits(text, keywords):
        hits = []
        for kw in (k.strip() for k in keywords.split(",")):
            if kw and re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", text, re.I):
                hits.append(kw)
        return hits

    # ---------------------------------------------------------------- persistence
    def _meta(self):
        m = self.meeting
        return {k: m.get(k) for k in ("id", "title", "started_at", "ended_at", "platform", "duration")}

    def _save(self):
        if not self.meeting:
            return
        with self._lock:
            if self.running:
                self.meeting["duration"] = fmt_ts(self.clock())
            data = json.dumps(self.meeting, ensure_ascii=False, indent=1)
            self._dirty = False
        path = TRANSCRIPTS_DIR / f"{self.meeting['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)

    def _autosave_loop(self):
        while True:
            time.sleep(AUTOSAVE_EVERY_S)
            if self.running and self._dirty:
                try:
                    self._save()
                except Exception:
                    pass

    def _levels_loop(self):
        while True:
            time.sleep(0.25)
            if self.running and self.capture:
                try:                 # a glitch must not end the level meters for the rest of a long meeting
                    self.emit({"type": "levels", "levels": self.capture.levels(), "elapsed": self.clock()})
                    for st in getattr(self.capture, "streams", []):
                        if getattr(st, "dropouts", 0):
                            self._warn_once(f"dropout:{st.source}",
                                            f"Some {'microphone' if st.source == 'mic' else 'meeting'} audio was lost "
                                            f"(the PC was too busy to read it in time). Close heavy programs; "
                                            f"words may be missing around this time.")
                except Exception:
                    pass
