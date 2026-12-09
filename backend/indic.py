"""Indian languages: AI4Bharat IndicConformer, one small CTC model per language (int8 ONNX, ~137 MB each).

Packs: nmukthap/vertexvoice-indic (Apache-2.0; derived from AI4Bharat IndicConformer, MIT, via OpenVoiceOS exports).
Languages: hi te kn ml bn mr gu pa ta. Each pack is downloaded the first time its language is needed.
Front end: NeMo log-mel (80 mels, n_fft 512, hop 160, Hann 400, pre-emphasis 0.97, per-feature normalisation),
greedy CTC decoding. Same small interface as WhisperONNX / ParakeetONNX (encode / decode).
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO = "nmukthap/vertexvoice-indic"
LANGS = {"hi", "te", "kn", "ml", "bn", "mr", "gu", "pa", "ta"}
FILES = ["model.int8.opt.onnx", "model.int8.opt.onnx.data", "vocab.txt", "mel_filters.json", "hanning_window.json"]


def downloaded(root, lang):
    return all((Path(root) / lang / f).exists() for f in FILES)


def download(root, lang):
    from huggingface_hub import hf_hub_download
    for f in FILES:
        hf_hub_download(REPO, f"{lang}/{f}", local_dir=str(root))


class IndicCTC:
    can_translate = False
    is_parakeet = True          # fast like Parakeet: also used for the live preview

    def __init__(self, root, lang, threads=None, preemph=0.97):
        d = Path(root) / lang
        self.lang = lang
        self.fb = np.asarray(json.loads((d / "mel_filters.json").read_text()), np.float32).T     # [80, 257]
        win = np.asarray(json.loads((d / "hanning_window.json").read_text()), np.float32)
        self.win = np.zeros(512, np.float32)
        off = (512 - len(win)) // 2
        self.win[off:off + len(win)] = win
        self.preemph = preemph
        self.vocab = [line.rsplit(" ", 1)[0] for line in (d / "vocab.txt").read_text(encoding="utf-8").splitlines()]
        self.blank = len(self.vocab) - 1
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) - 1)
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(d / "model.int8.opt.onnx"), so, providers=["CPUExecutionProvider"])

    def features(self, x):
        x = np.asarray(x, np.float32)
        n = len(x)
        if self.preemph:
            x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        x = np.pad(x, (256, 256))
        frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::160] * self.win
        spec = np.fft.rfft(frames, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        m = np.log(self.fb @ power.T + 2.0 ** -24)
        t = max(n // 160, 1)
        mean = m[:, :t].mean(axis=1, keepdims=True)
        std = np.sqrt(((m[:, :t] - mean) ** 2).sum(axis=1, keepdims=True) / max(t - 1, 1)) + 1e-5
        m = (m - mean) / std
        m[:, t:] = 0.0
        return m[None].astype(np.float32), np.array([t], np.int64)

    def encode(self, audio):
        feats, flen = self.features(audio)
        return self.sess.run(None, {"audio_signal": feats, "length": flen})[0][0]

    def decode(self, logprobs, language=None, task="transcribe", prompt="", max_tokens=None, **_):
        ids = logprobs.argmax(-1)
        out, prev = [], -1
        for i in ids:
            if i != prev and i != self.blank:
                out.append(int(i))
            prev = i
        text = "".join(self.vocab[i] for i in out if not self.vocab[i].startswith("<")).replace("▁", " ")
        text = re.sub(r"\s+", " ", text).strip()
        best = logprobs.max(-1)
        speech = ids != self.blank
        conf = float(best[speech].mean()) if speech.any() else -10.0
        return {"text": text, "language": self.lang, "lang_prob": 1.0,
                "no_speech": 0.0 if text else 1.0, "avg_logprob": conf}

    def transcribe(self, audio):
        return self.decode(self.encode(audio))
