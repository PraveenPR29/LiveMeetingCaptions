"""Speaker names: who is speaking? (diarization on onnxruntime, Smart-App-Control friendly)

1. Each caption utterance -> 80-dim Kaldi fbank (numpy) -> WeSpeaker ResNet34 ONNX -> 256-dim voice embedding
2. Online clustering: cosine similarity against each speaker's running centroid
   - similar enough            -> same speaker
   - different and long enough -> new "Speaker N"
3. Voice profiles: when you rename "Speaker 2" -> "Ravi", the voice is remembered in voices.json and
   recognised automatically in future meetings.  (Stored only on this PC; can be deleted in Settings.)
"""
import json
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort

from config import DATA_DIR, MODELS_DIR

SR = 16000
MODEL_PATH = MODELS_DIR / "speaker" / "wespeaker_en_voxceleb_resnet34_LM.onnx"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
             "wespeaker_en_voxceleb_resnet34_LM.onnx")
VOICES_FILE = DATA_DIR / "voices.json"

SAME_SPEAKER = 0.50        # cosine similarity to join an existing speaker
MERGE_SPEAKERS = 0.60      # two speakers whose centroids are this similar are one person
PROFILE_MATCH = 0.58       # stricter: to auto-label with a remembered name
MY_VOICE = "__my_voice__"  # key of the PC user's own enrolled voice in voices.json
MIN_NEW_SPEAKER_S = 1.5    # seconds of actual speech needed to create a new speaker
MIN_UPDATE_S = 1.0         # only update a centroid with reasonably long speech
MIN_RELIABLE_N = 2         # centroids built from fewer utterances are 'provisional'
MAX_EMBED_S = 10.0


# ---------------------------------------------------------------- Kaldi-compatible fbank (numpy)
def _mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)


def _kaldi_mel_banks(n_mels=80, n_fft=512, low=20.0, high=SR / 2):
    n_bins = n_fft // 2
    bin_hz = SR / n_fft
    mel_lo, mel_hi = _mel(low), _mel(high)
    delta = (mel_hi - mel_lo) / (n_mels + 1)
    mels = _mel(np.arange(n_bins) * bin_hz)
    banks = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = mel_lo + m * delta, mel_lo + (m + 1) * delta, mel_lo + (m + 2) * delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        banks[m] = np.maximum(0, np.where(mels <= center, up, down)) * ((mels > left) & (mels < right))
    return banks


_BANKS = _kaldi_mel_banks()
_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85      # povey window
_EPS = np.finfo(np.float32).eps


def fbank(audio):
    """torchaudio.compliance.kaldi.fbank(num_mel_bins=80, dither=0) equivalent, with mean normalisation."""
    x = audio.astype(np.float64) * 32768.0                  # model expects int16-range samples
    n = 1 + (len(x) - 400) // 160
    if n < 10:
        return None
    frames = np.lib.stride_tricks.as_strided(x, shape=(n, 400), strides=(x.strides[0] * 160, x.strides[0])).copy()
    frames -= frames.mean(axis=1, keepdims=True)                                   # remove DC
    frames[:, 1:] -= 0.97 * frames[:, :-1]                                         # pre-emphasis
    frames[:, 0] -= 0.97 * frames[:, 0]
    frames *= _WIN
    power = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2
    feats = np.log(np.maximum(power[:, :256] @ _BANKS.T, _EPS)).astype(np.float32)
    return feats - feats.mean(axis=0, keepdims=True)


def trim_silence(audio, frame=320):
    """Cut leading/trailing silence (VAD pre-roll and the 0.7 s end-of-utterance pause)."""
    n = len(audio) // frame
    if n < 3:
        return audio
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    thr = max(0.004, 0.12 * np.percentile(rms, 95))
    idx = np.where(rms > thr)[0]
    if not len(idx):
        return audio[:0]
    return audio[max(0, idx[0] - 2) * frame: min(n, idx[-1] + 3) * frame]


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class SpeakerEncoder:
    def __init__(self, path=MODEL_PATH):
        if not Path(path).exists():
            import urllib.request
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, str(path))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def embed(self, audio):
        audio = audio[: int(MAX_EMBED_S * SR)]
        feats = fbank(audio)
        if feats is None:
            return None
        return _unit(self.sess.run(None, {"feats": feats[None]})[0][0])


# ---------------------------------------------------------------- remembered voices
class VoiceProfiles:
    def __init__(self, path=VOICES_FILE):
        self.path = path
        self.lock = threading.Lock()
        try:
            self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except Exception:
            self.data = {}

    @classmethod
    def empty(cls):
        p = cls.__new__(cls)
        p.path, p.lock, p.data = None, threading.Lock(), {}
        return p

    def _save(self):
        if self.path:
            self.path.write_text(json.dumps(self.data), encoding="utf-8")

    def names(self):
        return [{"name": k, "samples": v.get("n", 1)} for k, v in sorted(self.data.items()) if k != MY_VOICE]

    # the PC user's own voice ("My voice" enrolment): tells the user apart from nearby people on the microphone
    def my_voice(self):
        p = self.data.get(MY_VOICE)
        return _unit(np.asarray(p["emb"], np.float32)) if p else None

    def set_my_voice(self, emb, seconds):
        with self.lock:
            self.data[MY_VOICE] = {"emb": [round(float(x), 5) for x in _unit(emb)], "n": 1, "seconds": seconds}
            self._save()

    def clear_my_voice(self):
        with self.lock:
            self.data.pop(MY_VOICE, None)
            self._save()

    def match(self, emb):
        best, best_sim = None, PROFILE_MATCH
        for name, p in self.data.items():
            if name == MY_VOICE:
                continue
            sim = float(np.dot(emb, _unit(p["emb"])))
            if sim > best_sim:
                best, best_sim = name, sim
        return best

    def remember(self, name, emb, n=1):
        with self.lock:
            old = self.data.get(name)
            if old:
                total = old.get("n", 1) + n
                emb = _unit(_unit(old["emb"]) * old.get("n", 1) + _unit(emb) * n)
                n = total
            self.data[name] = {"emb": [round(float(x), 5) for x in _unit(emb)], "n": int(n)}
            self._save()

    def forget(self, name=None):
        with self.lock:
            if name is None:
                self.data = {}
            else:
                self.data.pop(name, None)
            self._save()


# ---------------------------------------------------------------- per-meeting online clustering
class SpeakerTracker:
    """Assigns each utterance to a speaker id: S1, S2, ...  Thread-safe."""

    def __init__(self, encoder, profiles, existing=None):
        self.enc = encoder
        self.profiles = profiles
        self.lock = threading.Lock()
        self.spk = {}            # sid -> {"name", "sum": np.array, "n", "known": bool}
        for sid, s in (existing or {}).items():
            n = s.get("n", 0) if s.get("emb") else 0
            self.spk[sid] = {"name": s["name"], "n": n, "known": s.get("known", False),
                             "sum": _unit(s["emb"]) * n if n else np.zeros(256, dtype=np.float32)}

    def _next_id(self):
        i = 1
        while f"S{i}" in self.spk:
            i += 1
        return f"S{i}"

    def _generic_name(self):
        used = {s["name"] for s in self.spk.values()}
        i = 1
        while f"Speaker {i}" in used:
            i += 1
        return f"Speaker {i}"

    def assign(self, audio):
        """Returns sid, or None if the audio is too short to tell."""
        audio = trim_silence(audio)
        dur = len(audio) / SR
        if dur < 0.4:
            return None
        emb = self.enc.embed(audio)
        if emb is None:
            return None
        with self.lock:
            best, best_sim = None, -1.0
            for sid, s in self.spk.items():
                sim = float(np.dot(emb, _unit(s["sum"])))
                if sim > best_sim:
                    best, best_sim = sid, sim
            if best is not None and (best_sim >= SAME_SPEAKER or dur < MIN_NEW_SPEAKER_S):
                s = self.spk[best]
                if dur >= MIN_UPDATE_S and best_sim >= SAME_SPEAKER:
                    s["sum"] = s["sum"] + emb
                    s["n"] += 1
                    if not s["known"] and s["n"] in (3, 6, 10):      # recheck remembered voices as we learn
                        name = self.profiles.match(_unit(s["sum"]))
                        if name and name not in {x["name"] for x in self.spk.values()}:
                            s["name"], s["known"] = name, True
                return best
            if best is None and dur < 0.6:
                return None
            sid = self._next_id()
            name = self.profiles.match(emb)
            if name in {x["name"] for x in self.spk.values()}:
                name = None
            self.spk[sid] = {"name": name or self._generic_name(), "sum": emb.copy(), "n": 1, "known": bool(name)}
            return sid

    def consolidate(self):
        """Merge speakers that turned out to be the same voice. Returns [(src, dst), ...]."""
        merges = []
        with self.lock:
            changed = True
            while changed:
                changed = False
                ids = [s for s in self.spk if self.spk[s]["n"] > 0]
                best = None
                for i, a in enumerate(ids):
                    for b in ids[i + 1:]:
                        if self.spk[a]["known"] and self.spk[b]["known"]:
                            continue                      # never auto-merge two people you named
                        sim = float(np.dot(_unit(self.spk[a]["sum"]), _unit(self.spk[b]["sum"])))
                        if sim >= MERGE_SPEAKERS and (best is None or sim > best[0]):
                            best = (sim, a, b)
                if best:
                    _, a, b = best
                    A, B = self.spk[a], self.spk[b]
                    # keep the user-named / remembered one, else the one with more data, else the older id
                    keep_a = (A["known"], A["n"], -int(a[1:])) >= (B["known"], B["n"], -int(b[1:]))
                    dst, src = (a, b) if keep_a else (b, a)
                    self.spk[dst]["sum"] = self.spk[dst]["sum"] + self.spk[src]["sum"]
                    self.spk[dst]["n"] += self.spk[src]["n"]
                    del self.spk[src]
                    merges.append((src, dst))
                    changed = True
        return merges

    def name(self, sid):
        return self.spk[sid]["name"] if sid in self.spk else "Others"

    def rename(self, sid, name):
        with self.lock:
            if sid in self.spk:
                self.spk[sid]["name"], self.spk[sid]["known"] = name, True

    def merge(self, src, dst):
        with self.lock:
            if src in self.spk and dst in self.spk:
                self.spk[dst]["sum"] = self.spk[dst]["sum"] + self.spk[src]["sum"]
                self.spk[dst]["n"] += self.spk[src]["n"]
                del self.spk[src]

    def new_speaker(self):
        with self.lock:
            sid = self._next_id()
            self.spk[sid] = {"name": self._generic_name(), "sum": np.zeros(256, dtype=np.float32), "n": 0, "known": False}
            return sid

    def add_line_embedding(self, sid, emb):
        with self.lock:
            if sid in self.spk and emb is not None:
                self.spk[sid]["sum"] = self.spk[sid]["sum"] + emb
                self.spk[sid]["n"] += 1

    def export(self):
        with self.lock:
            return {sid: {"name": s["name"], "n": s["n"], "known": s["known"],
                          "emb": [round(float(x), 5) for x in _unit(s["sum"])] if s["n"] else None}
                    for sid, s in self.spk.items()}
