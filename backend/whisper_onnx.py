"""Whisper speech-to-text on onnxruntime (pure Python + numpy).

Why not faster-whisper? This PC has Windows Smart App Control enabled, which blocks
unsigned native DLLs (ctranslate2, av, sherpa-onnx). Microsoft's onnxruntime is allowed,
so we run the official Whisper ONNX export (onnx-community/whisper-*) directly.

Features: automatic language detection, transcribe or translate-to-English,
custom vocabulary prompt, no-speech / hallucination filtering.
"""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ort_providers import providers

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
CHUNK_SAMPLES = 30 * SAMPLE_RATE

LANG_NAMES = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
    "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu", "es": "Spanish",
    "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ja": "Japanese",
    "ko": "Korean", "zh": "Chinese", "ar": "Arabic", "nl": "Dutch", "tr": "Turkish", "id": "Indonesian",
}

HALLUCINATIONS = {
    "thank you.", "thanks for watching!", "thank you for watching.", "thanks for watching.",
    "you", "bye.", "please subscribe.", "subtitles by the amara.org community", ".", "...",
}


# ---------------------------------------------------------------- audio features
def _hz_to_mel(f):
    f = np.asanyarray(f, dtype=np.float64)
    f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0
    mel = f / f_sp
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mel)


def _mel_to_hz(m):
    m = np.asanyarray(m, dtype=np.float64)
    f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filters(n_mels):
    """Slaney-style mel filterbank, identical to librosa.filters.mel used by Whisper."""
    fftfreqs = np.linspace(0, SAMPLE_RATE / 2, 1 + N_FFT // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(SAMPLE_RATE / 2), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, len(fftfreqs)))
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)


def log_mel(audio, filters):
    audio = audio[:CHUNK_SAMPLES].astype(np.float32)
    audio = np.pad(audio, (0, CHUNK_SAMPLES - len(audio)))
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, N_FFT), strides=(padded.strides[0] * HOP, padded.strides[0]))
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2       # (frames, 201)
    mel = filters @ spec[:-1].T                                    # (n_mels, 3000)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)[None]       # (1, n_mels, 3000)


# ---------------------------------------------------------------- model
class WhisperONNX:
    def __init__(self, model_dir, threads=None):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.n_mels = cfg.get("num_mel_bins", 80)
        self.filters = mel_filters(self.n_mels)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) - 1)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        onnx_dir = model_dir / "onnx"
        enc = next(p for p in [onnx_dir / "encoder_model_quantized.onnx", onnx_dir / "encoder_model.onnx"] if p.exists())
        dec = next(p for p in [onnx_dir / "decoder_model_merged_quantized.onnx", onnx_dir / "decoder_model_merged.onnx"] if p.exists())
        self.encoder = ort.InferenceSession(str(enc), so, providers=providers())
        self.decoder = ort.InferenceSession(str(dec), so, providers=providers())

        self.dec_inputs = {i.name: i for i in self.decoder.get_inputs()}
        self.dec_outputs = [o.name for o in self.decoder.get_outputs()]
        self.past_names = [n for n in self.dec_inputs if n.startswith("past_key_values")]
        heads = cfg["decoder_attention_heads"]
        self.head_dim = cfg["d_model"] // heads
        self.heads = heads

        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tid = self.tok.token_to_id
        self.sot, self.eot = tid("<|startoftranscript|>"), tid("<|endoftext|>")
        self.transcribe_id, self.translate_id = tid("<|transcribe|>"), tid("<|translate|>")
        self.notimestamps = tid("<|notimestamps|>")
        self.sot_prev = tid("<|startofprev|>")
        self.nospeech = tid("<|nospeech|>") or tid("<|nocaptions|>")
        self.lang_ids = {}
        for code in self._all_lang_codes():
            t = tid(f"<|{code}|>")
            if t is not None:
                self.lang_ids[code] = t
        gen_path = model_dir / "generation_config.json"
        gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else {}
        self.suppress = np.array(gen.get("suppress_tokens", []), dtype=np.int64)
        self.begin_suppress = np.array(gen.get("begin_suppress_tokens", [220, self.eot]), dtype=np.int64)

    @staticmethod
    def _all_lang_codes():
        return ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
                "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
                "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
                "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
                "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
                "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
                "ba", "jw", "su", "yue"]

    # -------------------------------------------------- decoder helpers
    def _empty_past(self, enc_len):
        feeds = {}
        for n in self.past_names:
            dtype = np.float16 if "float16" in self.dec_inputs[n].type else np.float32
            seq = 0 if ".decoder." in n else enc_len
            feeds[n] = np.zeros((1, self.heads, seq, self.head_dim), dtype=dtype)
        return feeds

    def _step(self, ids, enc_out, past):
        feeds = {"input_ids": np.array([ids], dtype=np.int64), "encoder_hidden_states": enc_out}
        if past is None:
            feeds.update(self._empty_past(enc_out.shape[1]))
            use_cache = False
        else:
            feeds.update(past)
            use_cache = True
        if "use_cache_branch" in self.dec_inputs:
            feeds["use_cache_branch"] = np.array([use_cache])
        outs = self.decoder.run(None, feeds)
        result = dict(zip(self.dec_outputs, outs))
        new_past = {n.replace("present", "past_key_values"): v for n, v in result.items() if n.startswith("present")}
        if past is not None:        # cache branch passes encoder kv through; keep originals to be safe
            for n in new_past:
                if ".encoder." in n:
                    new_past[n] = past[n]
        return result["logits"][0].astype(np.float32), new_past

    def _mask(self, logits, first):
        logits = logits.copy()
        logits[self.eot + 1:] = -np.inf           # no special / timestamp tokens, only text or end
        if len(self.suppress):
            logits[self.suppress[self.suppress < len(logits)]] = -np.inf
        if first and len(self.begin_suppress):
            logits[self.begin_suppress] = -np.inf
        return logits

    @staticmethod
    def _log_softmax(x):
        x = x - np.max(x)
        return x - np.log(np.sum(np.exp(x)))

    # -------------------------------------------------- public
    def encode(self, audio):
        feats = log_mel(audio, self.filters)
        return self.encoder.run(None, {self.encoder.get_inputs()[0].name: feats})[0]

    def detect_language(self, enc_out, allowed=None):
        """Spoken language from the logits after <|startoftranscript|> alone, as openai/whisper detect_language()
        does (no prompt). allowed: codes to choose from (None = all). Returns (code, probability among them)."""
        logits, _ = self._step([self.sot], enc_out, None)
        codes = [c for c in (allowed or []) if c in self.lang_ids] or list(self.lang_ids)
        ids = np.array([self.lang_ids[c] for c in codes])
        lp = np.exp(self._log_softmax(logits[0][ids]))
        best = int(np.argmax(lp))
        return codes[best], float(lp[best])

    def decode(self, enc_out, language=None, task="transcribe", prompt="", max_tokens=200, allowed=None):
        """Returns dict(text, language, lang_prob, no_speech, avg_logprob, compression_ratio).
        allowed: language codes auto-detect may choose from (None = all 99)."""
        lang_prob = 1.0
        if not language or language == "auto":
            # v1.1: detect without the custom-words prompt (v1.0 detected after the prompt, which biased the
            # choice towards the prompt's language, unlike the reference implementation)
            language, lang_prob = self.detect_language(enc_out, allowed)
        prefix = []
        if prompt:
            p_ids = self.tok.encode(" " + prompt.strip(), add_special_tokens=False).ids[-100:]
            prefix = [self.sot_prev] + p_ids
        sot_pos = len(prefix)
        logits, past = self._step(prefix + [self.sot], enc_out, None)

        # no-speech probability comes from the SOT position (as in the reference)
        sot_logits = logits[sot_pos]
        probs = np.exp(self._log_softmax(sot_logits))
        no_speech = float(probs[self.nospeech]) if self.nospeech is not None else 0.0

        task_id = self.translate_id if task == "translate" else self.transcribe_id
        logits, past = self._step([self.lang_ids.get(language, self.lang_ids["en"]), task_id, self.notimestamps],
                                  enc_out, past)
        tokens, logprob_sum = [], 0.0
        cur = logits[-1]
        for i in range(max_tokens):
            masked = self._mask(cur, first=(i == 0))
            lsm = self._log_softmax(masked)
            nxt = int(np.argmax(lsm))
            logprob_sum += float(lsm[nxt])
            if nxt == self.eot:
                break
            tokens.append(nxt)
            if self._looping(tokens):
                break
            logits, past = self._step([nxt], enc_out, past)
            cur = logits[-1]
        text = self.tok.decode(tokens, skip_special_tokens=True).strip()
        return {
            "text": text,
            "language": language,
            "lang_prob": lang_prob,
            "no_speech": no_speech,
            "avg_logprob": logprob_sum / max(1, len(tokens) + 1),
            "compression_ratio": self._compression_ratio(text),
        }

    def score(self, enc_out, text, language="en", prompt=""):
        """log P(text | audio, prompt) under Whisper (teacher forcing: one decoder pass over the whole text).
        The prompt (previous sentences, meeting topic, custom words) is Whisper's documented context input."""
        prefix = []
        if prompt:
            prefix = [self.sot_prev] + self.tok.encode(" " + prompt.strip(), add_special_tokens=False).ids[-200:]
        head = prefix + [self.sot, self.lang_ids.get(language, self.lang_ids["en"]), self.transcribe_id,
                         self.notimestamps]
        body = self.tok.encode(" " + text.strip(), add_special_tokens=False).ids + [self.eot]
        logits, _ = self._step(head + body[:-1], enc_out, None)
        lp = 0.0
        for k, tok in enumerate(body):
            row = self._mask(logits[len(head) - 1 + k], first=(k == 0))
            lp += float(self._log_softmax(row)[tok])
        return lp, len(body)

    @staticmethod
    def _compression_ratio(text):
        """openai/whisper's repetition check: highly repetitive text compresses very well (ratio > 2.4)."""
        import zlib
        b = text.encode("utf-8")
        return len(b) / max(1, len(zlib.compress(b))) if b else 0.0

    @staticmethod
    def _looping(tokens, n=4, repeats=3):
        if len(tokens) < n * repeats:
            return False
        tail = tokens[-n:]
        return all(tokens[-n * (k + 1):len(tokens) - n * k] == tail for k in range(repeats))

    @staticmethod
    def is_junk(result):
        t = result["text"].strip()
        if not t or t.lower() in HALLUCINATIONS:
            return True
        if result["no_speech"] > 0.85 or (result["no_speech"] > 0.6 and result["avg_logprob"] < -1.0):
            return True
        if result.get("compression_ratio", 0) > 2.4:      # looping output (reference threshold)
            return True
        return result["avg_logprob"] < -1.5
