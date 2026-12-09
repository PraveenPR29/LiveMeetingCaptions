"""Silero VAD (MIT licence, ~2 MB ONNX): tells real speech apart from noise, music, typing and breathing.

Whisper "hallucinates" text ("Thank you.", "roll", "Sit.") when it is given audio without real speech.
Every utterance is checked here first; audio with too little speech is dropped before transcription.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from config import MODELS_DIR

SR = 16000
CHUNK = 512            # 32 ms at 16 kHz (what Silero v5 expects)
CONTEXT = 64           # v5 needs the last 64 samples of the previous chunk
MODEL_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"


def model_path():
    bundled = Path(__file__).resolve().parent / "silero_vad.onnx"      # shipped with the app (2 MB)
    return bundled if bundled.exists() else Path(MODELS_DIR) / "vad" / "silero_vad.onnx"


class SileroVAD:
    def __init__(self, path=None):
        path = Path(path or model_path())
        if not path.exists():
            import urllib.request
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, str(path))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def probs(self, audio):
        """Speech probability for each 32 ms chunk."""
        audio = np.asarray(audio, dtype=np.float32)
        n = len(audio) // CHUNK
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, CONTEXT), dtype=np.float32)
        sr = np.array(SR, dtype=np.int64)
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            x = np.concatenate([context, audio[i * CHUNK:(i + 1) * CHUNK][None]], axis=1)
            p, state = self.sess.run(None, {"input": x, "state": state, "sr": sr})
            out[i] = p[0, 0]
            context = x[:, -CONTEXT:]
        return out

    def speech(self, audio, threshold=0.5):
        """(seconds of speech, fraction of the utterance that is speech)."""
        p = self.probs(audio)
        if not len(p):
            return 0.0, 0.0
        speech = p >= threshold
        return float(speech.sum() * CHUNK / SR), float(speech.mean())

    def has_speech(self, audio, min_seconds=0.25, min_ratio=0.12):
        secs, ratio = self.speech(audio)
        return secs >= min_seconds and ratio >= min_ratio

    def stream(self):
        return SileroStream(self.sess)


class SileroStream:
    """Streaming Silero VAD for one audio source: feed 512-sample (32 ms) chunks in order, get speech probability.
    Keeps the model state and the 64-sample context between chunks, as the reference streaming iterator does.
    One instance per source, used only by that source's capture thread."""

    def __init__(self, sess):
        self.sess = sess
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)
        self.sr = np.array(SR, dtype=np.int64)

    def __call__(self, chunk):
        x = np.concatenate([self.context, np.asarray(chunk, np.float32)[None, :CHUNK]], axis=1)
        p, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.context = x[:, -CONTEXT:]
        return float(p[0, 0])
