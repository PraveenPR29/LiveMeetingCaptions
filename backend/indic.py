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

from ort_providers import providers

REPO = "nmukthap/vertexvoice-indic"
LANGS = {"hi", "te", "kn", "ml", "bn", "mr", "gu", "pa", "ta"}
FILES = ["model.int8.opt.onnx", "model.int8.opt.onnx.data", "vocab.txt", "mel_filters.json", "hanning_window.json"]


def mel_filterbank(n_mels, n_fft, sr=16000):
    """librosa.filters.mel(norm='slaney', htk=False), as NeMo uses. Matches the reference export to 7e-8."""
    def hz2mel(f):
        f = np.asarray(f, np.float64)
        return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-10) / 1000) / (np.log(6.4) / 27), f / (200 / 3))

    def mel2hz(m):
        m = np.asarray(m, np.float64)
        return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), m * (200 / 3))
    ff = np.fft.rfftfreq(n_fft, 1 / sr)
    mf = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    fd = np.diff(mf)
    r = mf[:, None] - ff[None, :]
    w = np.maximum(0, np.minimum(-r[:n_mels] / fd[:n_mels, None], r[2:] / fd[1:, None]))
    w *= (2 / (mf[2:] - mf[:n_mels]))[:, None]
    return w.astype(np.float32)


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
        # Front end = AI4Bharat/NeMo reference (AudioToMelSpectrogramPreprocessor, read from the official TorchScript
        # export): Slaney-normalised 80-mel filterbank and a symmetric 400-sample Hann window. The packs' own
        # mel_filters.json / hanning_window.json differ (other scaling, periodic window) and cost ~1/3 more errors
        # (Tamil CER 6.8% -> 5.3%, Hindi 2.9% -> 1.8% on 12 clips each), so they are not used.
        self.fb = mel_filterbank(80, 512)                                          # [80, 257]
        self.win = np.zeros(512, np.float32)
        self.win[56:456] = np.hanning(400).astype(np.float32)
        self.preemph = preemph
        self.vocab = [line.rsplit(" ", 1)[0] for line in (d / "vocab.txt").read_text(encoding="utf-8").splitlines()]
        self.blank = len(self.vocab) - 1
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) - 1)
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(d / "model.int8.opt.onnx"), so, providers=providers())

    def features(self, x):
        x = np.asarray(x, np.float32)
        n = len(x)
        if self.preemph:
            x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        x = np.pad(x, (256, 256), mode="reflect" if n > 256 else "constant")    # reference: reflect padding
        frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::160] * self.win
        spec = np.fft.rfft(frames, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        m = np.log(self.fb @ power.T + 2.0 ** -24)
        t = min(max(n // 160 + 1, 1), m.shape[1])                                # reference: n // hop + 1 frames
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
