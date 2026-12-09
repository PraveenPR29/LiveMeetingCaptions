"""Tamil + English speech recognition: Parakeet "Kili" (FastConformer-TDT, 0.6 B) in ONNX, CPU only.

Model:  shrirajh/parakeet-tamil-kili (weights CC BY-SA 4.0), a fine-tune of NVIDIA parakeet-tdt-0.6b-v3 for
        conversational Tamil and Tamil-English code-mixing. English words come out in Latin script.
Code:   numpy front end + greedy TDT decoder adapted from kili/infer/onnx_run.py (Apache-2.0).

Compared with Whisper it is much faster (one encoder pass, no autoregressive text decoder over the whole
vocabulary), needs no language choice, and does not invent text on silence the way Whisper does.
It has the same small interface as WhisperONNX (encode / decode / is_junk) so the session can use either.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

SR = 16000
REPO = "shrirajh/parakeet-tamil-kili"
FILES = ["onnx/meta.json", "onnx/frontend.npz", "onnx/dec.npz", "onnx/encoder_int8.onnx", "onnx/encoder_int8.onnx.data"]
TAMIL = re.compile(r"[஀-௿]")
LATIN = re.compile(r"[A-Za-z]")


def downloaded(d):
    return all((Path(d) / f).exists() for f in FILES)


def download(d):
    from huggingface_hub import hf_hub_download
    for f in FILES:
        hf_hub_download(REPO, f, local_dir=str(d))


class Frontend:
    """NeMo mel front end: pre-emphasis 0.97, STFT 512 / hop 160 / Hann 400, 128 Slaney mels, log, per-feature norm."""

    def __init__(self, cfg, fb, window):
        self.n_fft, self.hop = int(cfg["n_fft"]), int(cfg["hop_length"])
        self.preemph, self.guard, self.eps = float(cfg["preemph"]), float(cfg["log_guard"]), float(cfg["std_eps"])
        self.fb = np.asarray(fb, np.float32)
        self.win = np.zeros(self.n_fft, np.float32)
        off = (self.n_fft - len(window)) // 2
        self.win[off:off + len(window)] = window

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        n = len(x)
        x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        p = self.n_fft // 2
        x = np.pad(x, (p, p))
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[::self.hop] * self.win
        spec = np.fft.rfft(frames, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        m = np.log(self.fb @ power.T + self.guard)
        t = max(n // self.hop, 1)
        mean = m[:, :t].mean(axis=1, keepdims=True)
        std = np.sqrt(((m[:, :t] - mean) ** 2).sum(axis=1, keepdims=True) / max(t - 1, 1)) + self.eps
        m = (m - mean) / std
        m[:, t:] = 0.0
        return m[None].astype(np.float32), np.array([t], np.int64)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Decoder:
    """Prediction network (LSTM) + joint in numpy fp32 (weights from dec.npz)."""

    def __init__(self, w):
        self.w = w
        self.L = sum(1 for k in w if k.startswith("wih"))
        self.H = w["whh0"].shape[1]

    def init_state(self, blank):
        z = np.zeros((self.L, self.H), np.float32)
        return self.pred(blank, (z, z.copy()))

    def pred(self, label, state):
        w, (h, c) = self.w, state
        x = w["embed"][label]
        h2, c2 = np.empty_like(h), np.empty_like(c)
        for k in range(self.L):
            gates = w[f"wih{k}"] @ x + w[f"whh{k}"] @ h[k] + w[f"b{k}"]
            i, f, g, o = np.split(gates, 4)
            c2[k] = _sig(f) * c[k] + _sig(i) * np.tanh(g)
            h2[k] = _sig(o) * np.tanh(c2[k])
            x = h2[k]
        return w["pred_w"] @ x + w["pred_b"], (h2, c2)

    def joint(self, f_t, g):
        return self.w["joint_w"] @ np.maximum(f_t + g, 0) + self.w["joint_b"]


class ParakeetONNX:
    can_translate = False
    is_parakeet = True

    def __init__(self, d, threads=None):
        d = Path(d) / "onnx"
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.pieces, self.blank = meta["pieces"], int(meta["blank"])
        self.durations = list(meta["durations"])
        self.max_symbols = int(meta.get("max_symbols", 10))
        z = np.load(d / "frontend.npz", allow_pickle=False)
        self.front = Frontend(meta["features"], z["fb"], z["window"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) - 1)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.enc = ort.InferenceSession(str(d / "encoder_int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = Decoder(dict(np.load(d / "dec.npz", allow_pickle=False)))
        self.special = {i for i, p in enumerate(self.pieces) if p.startswith("<") and p.endswith(">")}

    # --- same shape as WhisperONNX: encode(audio) -> encoder output, decode(enc, ...) -> result dict
    def encode(self, audio):
        feats, flen = self.front(audio)
        f, n = self.enc.run(None, {"feats": feats, "flen": flen})
        return f[0], int(n[0])

    def decode(self, enc_out, language=None, task="transcribe", prompt="", max_tokens=None, **_):
        f, n = enc_out
        ids, frames = self._greedy(f, n)
        text = "".join(self.pieces[i] for i in ids if i not in self.special).replace("▁", " ")
        text = re.sub(r"\s+", " ", text).strip()
        ta, la = len(TAMIL.findall(text)), len(LATIN.findall(text))
        lang = "ta" if ta > la else "en"
        # crude "nothing was said" signal: very little text for a lot of audio
        speech_frames = max(1, n)
        return {"text": text, "language": lang, "lang_prob": 1.0,
                "no_speech": 0.0 if text else 1.0, "avg_logprob": 0.0,
                "density": len(ids) / speech_frames}

    def _greedy(self, f, t_end):
        blank, durations, V1 = self.blank, self.durations, self.blank + 1
        g, state = self.dec.init_state(blank)
        ids, t, sym = [], 0, 0
        while t < t_end:
            lo = self.dec.joint(f[t], g)
            k, d = int(lo[:V1].argmax()), durations[int(lo[V1:].argmax())]
            if k == blank:
                t += max(d, 1)
                sym = 0
                continue
            ids.append(k)
            g, state = self.dec.pred(k, state)
            if d == 0:
                sym += 1
                if sym >= self.max_symbols:
                    t, sym = t + 1, 0
            else:
                t, sym = t + d, 0
        return ids, t

    def transcribe(self, audio):
        return self.decode(self.encode(audio))
