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


def normalize(text, language="en", drop_fillers=True):
    """Scoring normalisation (applied to reference and hypothesis alike): Unicode NFC, lower case,
    punctuation removed, whitespace collapsed; English fillers (uh, um...) removed."""
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("’", "'").replace("‘", "'")
    t = t.lower()
    t = _PUNCT.sub(" ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)          # quotes, keep don't / it's
    words = t.split()
    if drop_fillers and language == "en":
        words = [w for w in words if w not in FILLERS]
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
