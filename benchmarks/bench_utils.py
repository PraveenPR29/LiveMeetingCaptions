"""Shared helpers for the benchmark: audio loading/resampling, text normalisation, WER/CER with error counts."""
import json
import re
import unicodedata
import wave
from pathlib import Path

import numpy as np

SR = 16000


# ------------------------------------------------------------------ audio
def resample(x, sr_in, sr_out=SR):
    """Band-limited FFT resampling of a whole clip (offline, high quality; no scipy needed)."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    X = np.fft.rfft(x.astype(np.float64))
    k = n_out // 2 + 1
    Y = np.zeros(k, dtype=complex)
    m = min(k, len(X))
    Y[:m] = X[:m]
    if sr_out < sr_in and m == k and n_out % 2 == 0:
        Y[-1] = Y[-1].real
    return (np.fft.irfft(Y, n_out) * (n_out / len(x))).astype(np.float32)


def _read_riff(path):
    """Minimal RIFF/WAVE reader: PCM (tag 1), IEEE float (tag 3) and WAVE_FORMAT_EXTENSIBLE."""
    import struct
    b = Path(path).read_bytes()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]          # sub-format GUID starts with the real tag
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt/data chunk")
    return fmt, data


def load_wav(path):
    """Any WAV (PCM 8/16/24/32-bit or float 32/64, any channels, any rate) -> float32 mono 16 kHz."""
    (tag, ch, sr, bits), raw = _read_riff(path)
    sw = bits // 8
    if tag == 3:
        x = np.frombuffer(raw[: len(raw) // sw * sw], "<f4" if sw == 4 else "<f8").astype(np.float32)
        if ch > 1:
            x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
        return resample(x, sr)
    raw = raw[: len(raw) // (sw * ch) * (sw * ch)]
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608
    else:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return resample(x, sr)


def save_wav(path, x, sr=SR):
    x = np.clip(np.asarray(x, np.float32), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def read_manifest(path):
    path = Path(path)
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            it["audio_path"] = str((path.parent / it["audio"]).resolve())
            items.append(it)
    return items


# ------------------------------------------------------------------ text
FILLERS = {"uh", "um", "hmm", "mm", "mhm", "ah", "er", "erm", "uhm", "huh", "hm", "mm-hmm", "uh-huh"}
_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)


_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9, "trillion": 10 ** 12}


def _words_to_numbers(words):
    """English number words -> digits for scoring: 'forty two point five' -> '42.5', 'seventeen billion' ->
    '17 billion' (scale words after a number stay words so '$17 billion' and 'seventeen billion' agree)."""
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if w in _ONES or w in _TENS:
            total, cur, j = 0, 0, i
            while j < len(words) and (words[j] in _ONES or words[j] in _TENS or words[j] == "hundred"
                                      or (words[j] == "and" and j + 1 < len(words) and words[j + 1] in _ONES | _TENS.keys())):
                v = words[j]
                if cur >= 10 and words[j - 1] != "hundred" and (v in _TENS or _ONES.get(v, 0) >= 10):
                    cur = cur * 100 + (_TENS.get(v) or _ONES[v])        # years: "twenty twenty one" -> 2021
                elif v in _ONES:
                    cur += _ONES[v]
                elif v in _TENS:
                    cur += _TENS[v]
                elif v == "hundred":
                    cur = max(cur, 1) * 100
                j += 1
            # "two thousand three hundred" -> 2300; "seventeen billion" (nothing after) stays "17 billion"
            while (j + 1 < len(words) and words[j] in ("thousand", "million", "billion")
                   and (words[j + 1] in _ONES or words[j + 1] in _TENS)):
                total += max(cur, 1) * _SCALES[words[j]]
                cur, j = 0, j + 1
                while j < len(words) and (words[j] in _ONES or words[j] in _TENS or words[j] == "hundred"):
                    v = words[j]
                    cur = cur + _ONES[v] if v in _ONES else cur + _TENS[v] if v in _TENS else max(cur, 1) * 100
                    j += 1
            num = str(total + cur)
            if j + 1 < len(words) and words[j] == "point" and words[j + 1] in _ONES:
                dec, j = "", j + 1
                while j < len(words) and words[j] in _ONES and _ONES[words[j]] < 10:
                    dec += str(_ONES[words[j]])
                    j += 1
                num += "." + dec
            out.append(num)
            i = j
        else:
            out.append(w)
            i += 1
    return out


def normalize(text, language="en", drop_fillers=True, numbers=True):
    """Scoring normalisation (applied to reference and hypothesis alike): Unicode NFC, lower case,
    punctuation removed, whitespace collapsed; English: fillers (uh, um...) removed and numbers written as digits
    ('seventeen' = '17', '$17' = '17', '5%' = '5 percent'), so number FORMATTING is not counted as an error."""
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("’", "'").replace("‘", "'")
    t = t.lower()
    if numbers and language == "en":
        t = re.sub(r"(?<=\d),(?=\d{3})", "", t)                 # 1,000 -> 1000
        t = t.replace("%", " percent").replace("$", " ")
        t = re.sub(r"(\d)\.(?!\d)", r"\1 ", t)                   # "17." end of sentence
        t = re.sub(r"(?<=\d)-(?=[a-z])", " ", t)
        t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", r"\1", t)
    t = re.sub(r"(?<=\d)\.(?=\d)", "decimalpoint", t)          # keep decimal points through punctuation removal
    t = _PUNCT.sub(" ", t)
    t = t.replace("decimalpoint", ".")
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)          # quotes, keep don't / it's
    words = t.split()
    if drop_fillers and language == "en":
        words = [w for w in words if w not in FILLERS]
    if numbers and language == "en":
        words = _words_to_numbers(words)
    return " ".join(words)


def align(ref, hyp):
    """Levenshtein alignment of two token lists -> (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ri != hyp[j - 1]))
    i, j, s, dl, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dl += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, dl, ins


def error_counts(reference, hypothesis, language="en"):
    r, h = normalize(reference, language), normalize(hypothesis, language)
    rw, hw = r.split(), h.split()
    ws, wd, wi = align(rw, hw)
    rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
    cs, cd, ci = align(rc, hc)
    return {"ref_words": len(rw), "sub": ws, "del": wd, "ins": wi,
            "ref_chars": len(rc), "c_sub": cs, "c_del": cd, "c_ins": ci}


def rates(c):
    w = (c["sub"] + c["del"] + c["ins"]) / max(1, c["ref_words"])
    ch = (c["c_sub"] + c["c_del"] + c["c_ins"]) / max(1, c["ref_chars"])
    return w, ch
