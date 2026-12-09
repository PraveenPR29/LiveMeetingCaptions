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
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort

from context_bias import BPETokenizer, apply_spelling, build_graph
from ort_providers import providers

SR = 16000
FRAME_S = 0.08          # one encoder frame = 10 ms hop x 8 subsampling
BIAS_MARGIN = 2.5       # nats the boosted path may lose vs the unboosted one, per custom word it introduces


def _logsumexp(x):
    m = x.max()
    return m + np.log(np.exp(x - m).sum())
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
        self.enc = ort.InferenceSession(str(d / "encoder_int8.onnx"), so, providers=providers())
        self.dec = Decoder(dict(np.load(d / "dec.npz", allow_pickle=False)))
        self.special = {i for i, p in enumerate(self.pieces) if p.startswith("<") and p.endswith(">")}
        # SentencePiece BPE: pieces are stored in merge order, so -index ranks merges exactly like the scores in
        # tokenizer.vocab (verified identical on English, technical and Tamil words)
        self.tokenizer = BPETokenizer(self.pieces, [-i for i in range(len(self.pieces))])
        self._graph, self._graph_key = None, None
        self.hotwords_used = []

    # --- custom vocabulary
    def set_hotwords(self, words, token_bonus=1.5):
        key = (tuple(words), token_bonus)
        if key == self._graph_key:
            return
        g, used = build_graph(words, self.tokenizer, token_bonus)
        self._graph, self._graph_key, self.hotwords_used = (None if g.empty else g), key, used

    # --- same shape as WhisperONNX: encode(audio) -> encoder output, decode(enc, ...) -> result dict
    def encode(self, audio):
        feats, flen = self.front(audio)
        f, n = self.enc.run(None, {"feats": feats, "flen": flen})
        return f[0], int(n[0])

    def decode(self, enc_out, language=None, task="transcribe", prompt="", max_tokens=None, hotwords=None, **_):
        """Greedy TDT decoding (the model's reference decoding), plus optional custom-word boosting.

        Returns text, language ('ta' / 'en', mixed=True when both scripts are present), genuine confidence
        (avg_logprob = mean log-probability of the emitted tokens; no_speech when nothing was emitted),
        word timestamps (seconds from the start of the audio) and, when boosting changed the text, raw_text =
        the unboosted model output."""
        f, n = enc_out
        if hotwords is not None:
            self.set_hotwords(hotwords)
        raw = self._greedy(f, n)
        best, boosted = raw, False
        if self._graph is not None:
            b = self._greedy(f, n, self._graph)
            if b["ids"] != raw["ids"]:
                # keep the boosted result only if (1) it contains more complete custom words than the plain output
                # (a partial match must not change other words) and (2) the model itself rates it nearly as likely
                # (scores without the bonus): BIAS_MARGIN nats allowed per custom word gained
                gained = self._count_phrases(b["ids"]) - self._count_phrases(raw["ids"])
                if gained > 0 and b["score"] >= raw["score"] - BIAS_MARGIN * gained:
                    best, boosted = b, True
        res = self._result(best, n)
        if self._graph is not None:
            spelled = apply_spelling(res["text"], self.hotwords_used)
            if spelled != res["text"] or boosted:
                res["raw_text"] = self._text(raw["ids"])          # the model's own output, kept unchanged
            res["text"] = spelled
            res["words"] = [[apply_spelling(w[0], self.hotwords_used), *w[1:]] for w in res["words"]]
        res["boosted"] = boosted
        return res

    def _text(self, ids):
        text = "".join(self.pieces[i] for i in ids if i not in self.special).replace("▁", " ")
        return re.sub(r"\s+", " ", text).strip()

    def _result(self, r, n):
        text = self._text(r["ids"])
        ta, la = len(TAMIL.findall(text)), len(LATIN.findall(text))
        letters = max(1, ta + la)
        lang = "ta" if ta >= la and ta else "en"
        mixed = ta > 0 and la > 0 and min(ta, la) / letters >= 0.15
        lps = r["token_lp"]
        return {"text": text, "language": lang, "mixed": mixed, "lang_prob": 1.0,
                "no_speech": 0.0 if r["ids"] else 1.0,
                "avg_logprob": float(np.mean(lps)) if lps else 0.0,
                "min_logprob": float(np.min(lps)) if lps else 0.0,
                "words": self._words(r["ids"], r["ts"], lps)}

    def _words(self, ids, ts, lps=None):
        """[word, start s, end s, confidence] - confidence = probability of the word's least likely token
        (the model's own posterior; punctuation tokens don't count)."""
        out = []
        lps = lps if lps is not None else [0.0] * len(ids)
        for i, (t, d), lp in zip(ids, ts, lps):
            if i in self.special:
                continue
            p = self.pieces[i]
            core = p.lstrip("▁")
            if out and core and not any(unicodedata.category(c)[0] in "LMN" for c in core):
                out[-1][0] += core                      # punctuation joins the previous word
                continue
            if p.startswith("▁") or not out:
                out.append([core, t, t + d, lp])
            else:
                out[-1][0] += p
                out[-1][2] = t + d
                out[-1][3] = min(out[-1][3], lp)
        return [[w, round(s * FRAME_S, 2), round(max(e, s + 1) * FRAME_S, 2), round(float(np.exp(m)), 3)]
                for w, s, e, m in out if w]

    def _count_phrases(self, ids):
        g, s, c = self._graph, 0, 0
        for i in ids:
            s = g.step(s, i)
            c += g.end[s]
        return c

    def _greedy(self, f, t_end, graph=None):
        """Greedy TDT (NeMo semantics). With a context graph, a token that continues a custom word gets a bonus,
        but only in the choice BETWEEN non-blank tokens: whether a token is emitted at all (blank vs non-blank) and
        the durations always follow the unboosted model, so boosting can change a word but never insert one.
        `score` is the path's log-probability under the model WITHOUT any bonus."""
        blank, durations, V1 = self.blank, self.durations, self.blank + 1
        g, state = self.dec.init_state(blank)
        ids, ts, lps, t, sym, score, cs = [], [], [], 0, 0, 0.0, 0
        while t < t_end:
            lo = self.dec.joint(f[t], g)
            tok, dur = lo[:V1], lo[V1:]
            tok_lp = tok - _logsumexp(tok)
            dur_lp = dur - _logsumexp(dur)
            k, di = int(tok_lp.argmax()), int(dur_lp.argmax())
            if k != blank and graph is not None:
                bonus = graph.bonus_tokens(cs)
                if bonus:
                    best_k, best_v = k, tok_lp[k]
                    for b_tok, b in bonus.items():
                        if b_tok != blank and tok_lp[b_tok] + b > best_v:
                            best_k, best_v = b_tok, tok_lp[b_tok] + b
                    k = best_k
            d = durations[di]
            score += float(tok_lp[k] + dur_lp[di])
            if k == blank:
                t += max(d, 1)
                sym = 0
                continue
            ids.append(k)
            ts.append((t, d))
            lps.append(float(tok_lp[k]))
            if graph is not None:
                cs = graph.step(cs, k)
            g, state = self.dec.pred(k, state)
            if d == 0:
                sym += 1
                if sym >= self.max_symbols:
                    t, sym = t + 1, 0
            else:
                t, sym = t + d, 0
        return {"ids": ids, "ts": ts, "token_lp": lps, "score": score}

    # --- second-pass verification support -----------------------------------------------------------------
    def pred_state(self, prefix_ids):
        """Prediction-network output and state after emitting prefix_ids (the text context before a window)."""
        g, st = self.dec.init_state(self.blank)
        for i in prefix_ids:
            g, st = self.dec.pred(i, st)
        return g, st

    def forced_score(self, f, frame0, frame1, prefix_ids, ids):
        """log P(ids | audio frames [frame0, frame1), text before = prefix_ids) under this TDT model, summed over
        all alignments (the transducer forward algorithm, as in TDT training). The model's own acoustic + internal
        language score for a candidate text on exactly that audio; used to compare alternatives on equal terms."""
        frame0, frame1 = max(0, frame0), min(len(f), frame1)
        T, U = frame1 - frame0, len(ids)
        if T <= 0:
            return -np.inf
        w = self.dec.w
        V1, D = self.blank + 1, self.durations
        g, st = self.pred_state(prefix_ids)
        gs = [g]
        for i in ids:
            g, st = self.dec.pred(i, st)
            gs.append(g)
        fw = f[frame0:frame1]
        NEG = -1e30
        blank_lp = np.empty((T, U + 1), np.float32)
        tok_lp = np.full((T, U + 1), NEG, np.float32)
        dur_lp = np.empty((T, U + 1, len(D)), np.float32)
        for u in range(U + 1):
            h = np.maximum(fw + gs[u][None, :], 0)
            lo = h @ w["joint_w"].T + w["joint_b"]                       # [T, V+1+durations]
            tl = lo[:, :V1]
            m = tl.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(tl - m).sum(axis=1))
            blank_lp[:, u] = tl[:, self.blank] - lse
            if u < U:
                tok_lp[:, u] = tl[:, ids[u]] - lse
            dl = lo[:, V1:]
            dm = dl.max(axis=1, keepdims=True)
            dur_lp[:, u] = dl - (dm + np.log(np.exp(dl - dm).sum(axis=1, keepdims=True)))
        maxd = max(D)
        alpha = np.full((T + maxd + 1, U + 1), NEG, np.float64)
        alpha[0, 0] = 0.0
        for t in range(T):
            for u in range(U + 1):
                a = alpha[t, u]
                if a <= NEG / 2:
                    continue
                for k, d in enumerate(D):
                    if d > 0:                                          # blank: advance d frames
                        alpha[t + d, u] = np.logaddexp(alpha[t + d, u], a + blank_lp[t, u] + dur_lp[t, u, k])
                    if u < U:                                          # token u: advance d frames (d may be 0)
                        alpha[t + d, u + 1] = np.logaddexp(alpha[t + d, u + 1], a + tok_lp[t, u] + dur_lp[t, u, k])
        return float(np.logaddexp.reduce(alpha[T:, U]))

    def transcribe(self, audio, hotwords=None):
        return self.decode(self.encode(audio), hotwords=hotwords)
