"""Selective second-pass verification of uncertain words (English lines from Parakeet).

1. Uncertain words: the first-pass model's own word confidence (token posteriors) below CONF_TAU.
   Lines without uncertain words are not re-processed at all.
2. Alternative hypothesis: Whisper (an independent model with a strong built-in language model) re-reads the
   line's audio, given the meeting context as its prompt: topic, custom words and the previous sentences.
3. Every place where the two transcripts differ AND the first-pass words there are uncertain becomes a
   candidate correction, compared on two independent kinds of evidence:
     * Parakeet acoustic check: log P(words | audio window) summed over all alignments, on the same audio window
       (one agreed word either side) for the original and the alternative wording;
     * Whisper context check: log P(sentence | audio, previous sentences) for both versions of the sentence.
   A correction is accepted only if Whisper prefers it by at least W_MARGIN nats AND Parakeet's acoustics do not
   reject it (it may lose at most K_MARGIN nats) AND the summed evidence favours it. Grammar alone cannot
   change a word: the acoustic model must agree that the audio supports the new words.
The original transcript is always kept (raw_text / corrections list); nothing is changed by text rules.
"""
import difflib
import re

import numpy as np

CONF_TAU = 0.9          # words below this confidence are "uncertain" (catches ~51% of errors on real speech)
W_MARGIN = 2.0          # Whisper must prefer the correction by this many nats ...
K_MARGIN = 1.0          # ... and Parakeet may disfavour it by at most this many nats (chosen on dev clips)
MAX_LEN_CHANGE = 1      # a correction may add/remove at most one word, and never deletes heard words:
                        # measured, Whisper's deletions of disfluent / repeated words made captions worse
FRAME_S = 0.08
_PUNCT = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)


def strip(w):
    return _PUNCT.sub("", w)


def norm(w):
    return strip(w).lower()


class Verifier:
    def __init__(self, kili, whisper):
        self.kili, self.whisper = kili, whisper

    def uncertain(self, words):
        return [i for i, w in enumerate(words) if len(w) > 3 and w[3] < CONF_TAU]

    def candidates(self, kwords, wtext, flagged):
        """Differences between the first-pass words and the alternative transcript that touch uncertain words."""
        a = [norm(w[0]) for w in kwords]
        bw = [strip(w) for w in wtext.split() if strip(w)]
        b = [w.lower() for w in bw]
        out = []
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        fl = set(flagged)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            touched = set(range(i1, i2)) if i2 > i1 else {i1 - 1, i1}
            if not touched & fl:
                continue
            new = bw[j1:j2]
            if not new or abs(len(new) - (i2 - i1)) > MAX_LEN_CHANGE:
                continue                                  # no deletions of heard words, no large rewrites
            out.append((i1, i2, new))
        return out

    def check(self, f, n, kwords, i1, i2, new_words, enc_w, context, language="en"):
        """Evidence for replacing kwords[i1:i2] by new_words: (Parakeet delta, Whisper delta)."""
        L, R = i1 - 1, i2                                    # agreed neighbour words as anchors
        start = kwords[L][1] if L >= 0 else 0.0
        end = kwords[R][2] if R < len(kwords) else n * FRAME_S
        f0, f1 = int(start / FRAME_S) - 2, int(np.ceil(end / FRAME_S)) + 2
        plain = [strip(w[0]) for w in kwords]
        tok = self.kili.tokenizer.encode
        prefix = tok(" ".join(w for w in plain[:max(L, 0)] if w)) or []
        left = plain[L:L + 1] if L >= 0 else []
        right = plain[R:R + 1] if R < len(kwords) else []
        orig_ids = tok(" ".join(left + plain[i1:i2] + right))
        if orig_ids is None:
            return None
        k_orig = self.kili.forced_score(f, f0, f1, prefix, orig_ids)
        k_new = -np.inf
        for variant in {tuple(new_words), tuple(w.lower() for w in new_words),
                        tuple(w[:1].upper() + w[1:] for w in new_words)}:
            ids = tok(" ".join(left + list(variant) + right))
            if ids is not None:
                k_new = max(k_new, self.kili.forced_score(f, f0, f1, prefix, ids))
        orig_text = " ".join(w for w in plain if w)
        new_text = " ".join(w for w in plain[:i1] + list(new_words) + plain[i2:] if w)
        w_orig, _ = self.whisper.score(enc_w, orig_text, language, context)
        w_new, _ = self.whisper.score(enc_w, new_text, language, context)
        return float(k_new - k_orig), float(w_new - w_orig)

    @staticmethod
    def accept(dk, dw):
        return dw >= W_MARGIN and dk >= -K_MARGIN and dk + dw > 0

    def verify(self, audio, kres, context="", language="en", enc=None, collect=False):
        """kres: first-pass Parakeet result for this audio. Returns None when nothing is uncertain, else
        {"text", "corrections": [...], "alternative": whisper text, "checked": [...] (with collect)}."""
        kwords = kres.get("words") or []
        flagged = self.uncertain(kwords)
        if not flagged:
            return None
        f, n = enc if enc is not None else self.kili.encode(audio)
        enc_w = self.whisper.encode(audio)
        alt = self.whisper.decode(enc_w, language=language, prompt=context)["text"]
        checked, accepted = [], []
        for i1, i2, new in self.candidates(kwords, alt, flagged):
            ev = self.check(f, n, kwords, i1, i2, new, enc_w, context, language)
            if ev is None:
                continue
            dk, dw = ev
            item = {"i1": i1, "i2": i2, "from": " ".join(w[0] for w in kwords[i1:i2]), "to": " ".join(new),
                    "dk": round(dk, 2), "dw": round(dw, 2), "accepted": self.accept(dk, dw)}
            checked.append(item)
            if item["accepted"]:
                accepted.append(item)
        words = [w[0] for w in kwords]
        for c in sorted(accepted, key=lambda c: -c["i1"]):  # apply right to left, keep the original punctuation
            tail = re.search(r"[^\w]+$", words[c["i2"] - 1]) if c["i2"] > c["i1"] else None
            new = c["to"].split()
            if new and tail:
                new[-1] += tail.group(0)
            if new and c["i1"] < len(words) and words[c["i1"]][:1].isupper():
                new[0] = new[0][:1].upper() + new[0][1:]
            words[c["i1"]:c["i2"]] = new
        out = {"text": " ".join(words), "corrections": [{k: c[k] for k in ("from", "to", "dk", "dw")} for c in accepted],
               "alternative": alt}
        if collect:
            out["checked"] = checked
        return out
