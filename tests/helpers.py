"""Shared test helpers: paths, synthetic signals, fake (mock) recognition engines, a Session without devices."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
MODELS = ROOT / "models"
DATA = ROOT / "benchmarks" / "data"
os.environ.setdefault("LMC_DATA_DIR", tempfile.mkdtemp(prefix="lmc-test-"))   # never touch real transcripts
os.environ.setdefault("LMC_MODELS_DIR", str(MODELS))
for p in (str(BACKEND), str(ROOT / "benchmarks")):
    if p not in sys.path:
        sys.path.insert(0, p)

SR = 16000


def tone_speech(seconds, level=0.1, f0=180.0, seed=0):
    """Speech-like synthetic signal (harmonics with syllable-rate amplitude modulation). Synthetic: only for
    segmentation logic with a fake VAD, never for recognition accuracy."""
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)
    x = x * env
    return (level * x / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)


def silence(seconds, level=0.0, seed=1):
    n = int(seconds * SR)
    if level <= 0:
        return np.zeros(n, np.float32)
    return (np.random.default_rng(seed).standard_normal(n) * level).astype(np.float32)


class EnergyFakeVAD:
    """Deterministic stand-in for SileroStream: speech probability 1 when the block is loud enough."""

    def __init__(self, threshold=0.01):
        self.threshold = threshold

    def __call__(self, block):
        return 1.0 if float(np.sqrt(np.mean(block ** 2))) > self.threshold else 0.0


def feed(stream, audio, block=512, clock=None):
    clock = clock if clock is not None else {"t": 0.0}
    stream.clock = lambda: clock["t"]
    for i in range(0, len(audio) - block + 1, block):
        stream._process(audio[i:i + block])
        clock["t"] += block / SR
    return clock


class FakeEngine:
    """Mock recognition engine: text says which engine heard how many seconds; can fail on demand."""

    def __init__(self, name, language="en", text=None, fail=False, avg_logprob=-0.1):
        self.name, self.language, self.text, self.fail, self.avg_logprob = name, language, text, fail, avg_logprob
        self.calls = []

    def encode(self, audio):
        if self.fail:
            raise RuntimeError(f"{self.name} exploded")
        return audio

    def decode(self, enc, **kw):
        self.calls.append((len(enc) / SR, kw))
        text = self.text if self.text is not None else f"{self.name} {len(enc) / SR:.1f}s"
        return {"text": text, "language": self.language, "lang_prob": 1.0, "no_speech": 0.0,
                "avg_logprob": self.avg_logprob, "words": []}


def make_session(settings=None, engines=None):
    """A Session in 'running' state without audio devices or real models; _engine_for returns fake engines."""
    import config
    import session as S
    st = dict(config.DEFAULTS)
    st.update(settings or {})
    events = []
    s = S.Session(events.append, lambda: st)
    s.model, s.model_name, s.model_state = FakeEngine("main"), "tamil-english", "ready"
    engines = engines or {}

    def engine_for(lang):
        key = {None: "kili", "en": "kili", "ta": "kili"}.get(lang, f"eng-{lang}")
        e = engines.get(key) or engines.get("*")
        if e is None or getattr(e, "missing", False):
            s._engine_errors[key] = "not available"
            return key, None
        return key, e
    s._engine_for = engine_for
    s.meeting = {"id": "test", "lines": [], "speakers": {}, "settings": {}, "title": "t", "started_at": "",
                 "duration": ""}
    s.running = True
    return s, st, events
