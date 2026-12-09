"""Caption session: audio capture -> Whisper -> caption lines -> events + auto-save."""
import difflib
import json
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from audio_capture import AudioCapture, SAMPLE_RATE
from config import MODELS_DIR, TRANSCRIPTS_DIR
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
PARAKEET = "tamil-english"       # Parakeet Kili: Tamil + English (code-mixed), ~40x faster than Whisper turbo
LIVE_PREVIEW_MODEL = "small"     # fast model for the grey "being spoken" text when the final model is large
SMALL_MODELS = ("tiny", "base", "small", PARAKEET)     # fast enough to also do the live preview themselves
WHO = {"system": "Others", "mic": "You"}
PARTIAL_EVERY_S = 2.0
PARTIAL_EVERY_FAST_S = 0.6       # Parakeet: ~0.1 s per preview, so the grey text can follow speech closely
MERGE_GAP_S = 1.5                # queued utterances closer than this (same speaker source) are transcribed together
MERGE_MAX_S = 25.0               # ... up to this length (Whisper's window is 30 s)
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


def ensure_model(name, emit):
    d = model_dir(name)
    if name == PARAKEET:
        if not parakeet.downloaded(d):
            emit({"type": "status", "state": "downloading",
                  "message": "Downloading the Tamil + English speech model (about 1 GB, one time)…"})
            parakeet.download(d)
        return d
    if (d / "onnx").exists() and (d / "tokenizer.json").exists():
        return d
    emit({"type": "status", "state": "downloading", "message": f"Downloading Whisper {name} model (one time)…"})
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_REPOS[name], local_dir=str(d), allow_patterns=[
        "onnx/encoder_model_quantized.onnx", "onnx/decoder_model_merged_quantized.onnx", "*.json"])
    return d


class Session:
    def __init__(self, emit, get_settings):
        self.emit = emit
        self.get_settings = get_settings
        self.model = None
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
        self._last_partial = {}
        self._last_lang = None
        self._pending_bookmark = False
        self._dirty = False
        self.speaker_enc = None
        self.profiles = VoiceProfiles()
        self.tracker = None
        self._diarize = set()
        self._eng = self._eng_preview = None
        self._eng_ready = threading.Event()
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
            # with it, download the better one in the background, then switch to it.
            if (name not in ("tiny", "base", "small") and not self._downloaded(name) and self.model is None
                    and self._downloaded(LIVE_PREVIEW_MODEL)):
                self.load_model(LIVE_PREVIEW_MODEL)
                self.emit({"type": "status", "state": "ready",
                           "message": f"Captions ready · downloading {model_label(name)} (about 1 GB) in the background…"})
                d = ensure_model(name, lambda m: None)
                accurate = make_model(name, d)
                accurate.decode(accurate.encode(__import__("numpy").zeros(SAMPLE_RATE, dtype="float32")))
                self.preview_model = accurate if name in SMALL_MODELS else self.model
                self.model, self.model_name = accurate, name
                self.emit({"type": "status", "state": "ready", "message": f"{model_label(name)} ready"})
                self.emit({"type": "toast", "message": "✨ Accurate speech model ready"})
                return
            d = ensure_model(name, self.emit)
            self.model = make_model(name, d)
            self.model_name = name
            self.model.decode(self.model.encode(__import__("numpy").zeros(SAMPLE_RATE, dtype="float32")))  # warm-up
            # Large Whisper models are accurate but slower: show the live preview with the fast model, then
            # replace each line with the accurate result.
            if name not in SMALL_MODELS:
                self.emit({"type": "status", "state": "loading", "message": "Loading the live-preview model…"})
                self.preview_model = WhisperONNX(ensure_model(LIVE_PREVIEW_MODEL, self.emit))
            else:
                self.preview_model = self.model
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
        return (d / "onnx" / "encoder_model_quantized.onnx").exists() and (d / "tokenizer.json").exists()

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
            "settings": {k: s[k] for k in ("model", "language", "source", "translate")},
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
        self._last_partial, self._last_lang, self._pending_bookmark = {}, None, False
        self._last_sid = {}
        self._prepare_engine(s["language"])
        self._t0 = time.time()
        self.capture = AudioCapture(sources, self._on_utterance, self.clock)
        errors = self.capture.start()
        self.running = True
        self._worker_done = threading.Event()
        threading.Thread(target=self._worker, daemon=True, name="transcriber").start()
        self._save()
        self.emit({"type": "started", "meeting": self._meta()})
        for e in errors:
            self.emit({"type": "warning", "message": f"Audio source failed: {e}"})
        return {"ok": True, "id": self.meeting["id"], "warnings": errors}

    def stop(self):
        if not self.running:
            return {"ok": False, "error": "Not running"}
        self.capture.stop()
        self.running = False
        self._q.put(None)                 # worker drains remaining utterances, then exits
        self._worker_done.wait(timeout=60)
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
    def _on_utterance(self, source, audio, t_start):
        self._q.put(("final", source, audio, t_start, self.clock()))

    def _worker(self):
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    if self.running:
                        self._maybe_partial()
                    continue
                stop = item is None
                items = [] if stop else [item]
                while True:                              # take everything already waiting
                    try:
                        it = self._q.get_nowait()
                    except queue.Empty:
                        break
                    if it is None:
                        stop = True
                    else:
                        items.append(it)
                self._eng_ready.wait()                   # model for this language may still be downloading
                for it in self._merge(items):
                    self._final(*it[1:])
                if stop:
                    break
        finally:
            self._worker_done.set()

    @staticmethod
    def _merge(items):
        """Join back-to-back utterances from the same source into one transcription, so a slower,
        accurate model keeps up with fast conversation (one encoder pass instead of several)."""
        import numpy as np
        out = []
        for it in items:
            _, source, audio, t0, t1 = it
            if out:
                _, ps, pa, p0, p1 = out[-1]
                if ps == source and t0 - p1 <= MERGE_GAP_S and (len(pa) + len(audio)) / SAMPLE_RATE <= MERGE_MAX_S:
                    gap = np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)
                    out[-1] = ("final", source, np.concatenate([pa, gap, audio]), p0, t1)
                    continue
            out.append(it)
        return out

    # ---------------------------------------------------------------- engine per language
    # Each language gets the model that is best at it:
    #   auto / Tamil / English   -> the main model (default Parakeet Kili: Tamil + English, code-mixed)
    #   Hindi, Telugu, Kannada…  -> AI4Bharat IndicConformer for that language (137 MB, downloaded when first used)
    #   any other / "any"        -> Whisper (all languages; Large v3 Turbo)
    def _prepare_engine(self, lang):
        self._eng, self._eng_preview = self.model, self.preview_model
        self._eng_ready = threading.Event()
        if lang in ("auto", "ta", "en"):
            self._eng_ready.set()
            return
        threading.Thread(target=self._load_engine, args=(lang,), daemon=True, name="engine").start()

    def _load_engine(self, lang):
        try:
            if lang in indic.LANGS:
                self._indic = getattr(self, "_indic", {})
                if lang not in self._indic:
                    root = MODELS_DIR / "indic"
                    if not indic.downloaded(root, lang):
                        self.emit({"type": "status", "state": "downloading",
                                   "message": f"Downloading the {LANG_NAMES.get(lang, lang)} speech model (137 MB, one time)…"})
                        indic.download(root, lang)
                    self._indic[lang] = indic.IndicCTC(root, lang)
                self._eng = self._eng_preview = self._indic[lang]
            elif not isinstance(self.model, WhisperONNX):         # main model is Parakeet: other languages -> Whisper
                if getattr(self, "_whisper_big", None) is None:
                    self.emit({"type": "status", "state": "loading", "message": "Loading Whisper (all languages)…"})
                    self._whisper_big = WhisperONNX(ensure_model("large-v3-turbo", self.emit))
                self._eng, self._eng_preview = self._whisper_big, self._translator() or self._whisper_big
            self.emit({"type": "status", "state": "ready",
                       "message": f"Captions ready · {LANG_NAMES.get(lang, 'any language')}"})
        except Exception as e:
            self.emit({"type": "warning", "message": f"Could not load the speech model for this language: {e}"})
        finally:
            self._eng_ready.set()

    def _language_arg(self):
        lang = self.get_settings()["language"]
        return None if lang in ("auto", "any") else lang

    def _transcribe(self, audio, translate=False, model=None, preview=False):
        s = self.get_settings()
        model = model or getattr(self, "_eng", None) or self.model
        lang = self._language_arg()
        enc = model.encode(audio)
        if preview and lang is None and self._last_lang:
            lang = self._last_lang                       # preview: reuse the accurate model's language
        # Whisper on Auto only chooses among the languages people here speak (English + Indian languages), so a short
        # or unclear sentence is never turned into Spanish... ("Auto: any language" lifts this restriction)
        allowed = None if s["language"] == "any" else \
            [c.strip() for c in s.get("auto_languages", "").split(",") if c.strip()] or None
        res = model.decode(enc, language=lang, prompt=s.get("custom_words", ""), allowed=allowed)
        if preview:
            return res
        # short utterances are easy to mis-detect: stick to the last confident language
        if lang is None and res["lang_prob"] < 0.5 and self._last_lang and res["language"] != self._last_lang:
            res = model.decode(enc, language=self._last_lang, prompt=s.get("custom_words", ""))
        elif lang is None and res["lang_prob"] >= 0.7:
            self._last_lang = res["language"]
        if translate and res["language"] != "en" and not WhisperONNX.is_junk(res):
            tr = model if getattr(model, "can_translate", True) else self._translator()
            if tr is not None:
                res["translation"] = tr.decode(tr.encode(audio) if tr is not model else enc,
                                               language=res["language"], task="translate")["text"]
        return res

    def _translator(self):
        """Parakeet only transcribes; English translation uses Whisper (loaded the first time it's needed)."""
        if isinstance(self.preview_model, WhisperONNX):
            return self.preview_model
        if getattr(self, "_tr_model", None) is None:
            try:   # (not Large v3 Turbo: it was trained without the translate task and only repeats the text)
                self._tr_model = WhisperONNX(ensure_model(LIVE_PREVIEW_MODEL, lambda m: None))
            except Exception as e:
                self._tr_model = False
                self.emit({"type": "warning", "message": f"Translation unavailable: {e}"})
        return self._tr_model or None

    def _maybe_partial(self):
        if not self.capture:
            return
        for st in self.capture.streams:
            audio, t0 = st.current_audio()
            if audio is None or len(audio) < SAMPLE_RATE:
                continue
            if not self._eng_ready.is_set():
                return
            pm = self._eng_preview or self._eng
            every = PARTIAL_EVERY_FAST_S if getattr(pm, "is_parakeet", False) else PARTIAL_EVERY_S
            if time.time() - self._last_partial.get(st.source, 0) < every:
                continue
            self._last_partial[st.source] = time.time()
            res = self._transcribe(audio, model=pm, preview=True)
            if not WhisperONNX.is_junk(res) and st.in_speech:
                self.emit({"type": "partial", "source": st.source, "who": WHO[st.source],
                           "text": res["text"], "language": res["language"]})
            return                                   # one partial per idle tick keeps CPU free

    def _is_echo(self, text, t):
        """Without headphones the mic hears the speakers: drop mic lines that repeat system lines."""
        recent = [l["text"].lower() for l in self.meeting["lines"][-8:]
                  if l["type"] == "caption" and l["source"] == "system" and abs(l["t"] - t) < 15]
        return any(difflib.SequenceMatcher(None, text.lower(), r).ratio() > 0.6 for r in recent)

    def _final(self, source, audio, t_start, t_end):
        s = self.get_settings()
        # no real speech (noise, music, typing, breathing)? skip it: this is where invented text comes from
        if self.vad is not None and not self.vad.has_speech(audio):
            self.emit({"type": "partial_clear", "source": source})
            return
        res = self._transcribe(audio, translate=s.get("translate"))
        self.emit({"type": "partial_clear", "source": source})
        if WhisperONNX.is_junk(res):
            return
        if source == "mic" and self._is_echo(res["text"], t_start):
            return
        speaker, who = ("you", "You") if source == "mic" else ("others", "Others")
        if source in self._diarize and self.tracker:
            try:
                sid = self.tracker.assign(audio) or self._last_sid.get(source)
                for src, dst in self.tracker.consolidate():      # e.g. S3 turned out to be S2
                    with self._lock:
                        self._relabel(self.meeting, src, dst)
                    self._last_sid = {k: (dst if v == src else v) for k, v in self._last_sid.items()}
                    if sid == src:
                        sid = dst
            except Exception:
                sid = None
            if sid:
                self._last_sid[source] = sid
                speaker, who = sid, self.tracker.name(sid)
        line = {
            "type": "caption",
            "id": len(self.meeting["lines"]),
            "t": round(t_start, 2), "t_end": round(t_end, 2), "ts": fmt_ts(t_start),
            "source": source, "speaker": speaker, "who": who,
            "text": res["text"],
            "language": res["language"],
            "language_name": LANG_NAMES.get(res["language"], res["language"]),
            "bookmarked": False,
        }
        if res.get("translation"):
            line["translation"] = res["translation"]
        hits = self._alert_hits(line["text"] + " " + line.get("translation", ""), s.get("alert_keywords", ""))
        if hits:
            line["alerts"] = hits
        with self._lock:
            if self._pending_bookmark:
                line["bookmarked"], self._pending_bookmark = True, False
            self.meeting["lines"].append(line)
            self._dirty = True
            relabel = self._sync_speakers_locked() if self.tracker else None
        self.emit({"type": "caption", "line": line})
        if relabel is not None:
            self.emit(relabel)
        if hits:
            self.emit({"type": "alert", "keywords": hits, "line": line})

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
            sp = out.setdefault(sid, {"name": l["who"], "known": True, "lines": 0, "seconds": 0.0})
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
                self.emit({"type": "levels", "levels": self.capture.levels(), "elapsed": self.clock()})
