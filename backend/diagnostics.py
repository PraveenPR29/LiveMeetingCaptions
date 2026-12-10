"""Audio diagnostics and source intelligence (no recognition involved).

* WavWriter: optional raw recording of each source (opt-in "Save meeting audio"), 16 kHz 16-bit mono.
* echo_score(): does the microphone contain the system (meeting) audio? GCC-PHAT cross-correlation between the
  microphone signal and the system playback over 0-500 ms acoustic delays. A loudspeaker echo gives a sharp,
  strong peak; unrelated speech (you, a nearby person) does not. Used to drop duplicate remote speech heard by
  the microphone, and in the audio check.
* analyze(): levels, noise floor, clipping, speech share (Silero VAD), overlap of the two sources, echo.
"""
import json
import threading
import time
import wave
from pathlib import Path

import numpy as np

SR = 16000
BLOCK = 512


class WavWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._w = wave.open(str(self.path), "wb")
        self._w.setnchannels(1)
        self._w.setsampwidth(2)
        self._w.setframerate(SR)
        self._lock = threading.Lock()

    def write(self, x):
        with self._lock:
            if self._w is not None:
                self._w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    def close(self):
        with self._lock:
            if self._w is not None:
                self._w.close()
                self._w = None


def _db(x):
    return float(20 * np.log10(max(float(x), 1e-9)))


def _log_bands(x, nfft=512, hop=256, lo=300, hi=3400):
    n = 1 + (len(x) - nfft) // hop
    if n <= 0:
        return np.zeros((0, 0))
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop][:n] * np.hanning(nfft)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    f = np.fft.rfftfreq(nfft, 1 / SR)
    edges = np.geomspace(lo, hi, 17)                 # 16 log-spaced bands across the speech range
    bands = [mag[:, (f >= a) & (f < b)].sum(axis=1) for a, b in zip(edges[:-1], edges[1:])]
    return np.log(np.stack(bands, axis=1) + 1e-6)    # [frames, 16]


def echo_score(mic, system, max_lag_s=0.5, hop=256):
    """How much of the system (meeting) playback is in the microphone signal: correlation of the speech-band
    spectral envelopes (16 log bands, 300-3400 Hz) at the best acoustic delay 0-500 ms. Robust to room
    reverberation, loudspeaker distortion and level. ~0 for unrelated speech, high for loudspeaker echo.
    Returns (score, delay_s)."""
    n = min(len(mic), len(system))
    if n < SR // 2:
        return 0.0, 0.0
    a, b = mic[:n].astype(np.float64), system[:n].astype(np.float64)
    if np.sqrt(np.mean(b ** 2)) < 1e-4 or np.sqrt(np.mean(a ** 2)) < 1e-4:
        return 0.0, 0.0
    A, B = _log_bands(a), _log_bands(b)
    # spectral SHAPE only: remove each frame's overall loudness, so the on/off rhythm that any two speech
    # signals share by chance does not count - an echo carries the same formant movements, other voices don't
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    active = _log_bands(b).mean(axis=1)
    keep_b = active > np.percentile(active, 40)          # frames where the playback is actually sounding
    best, best_lag = -1.0, 0
    for lag in range(0, int(max_lag_s * SR / hop) + 1):  # the mic lags the playback (speaker -> air -> mic)
        x, y = A[lag:], B[: len(A) - lag]
        sel = keep_b[: len(A) - lag]
        x, y = x[sel], y[sel]
        if len(x) < 8:
            break
        x = x - x.mean(axis=0)
        y = y - y.mean(axis=0)
        c = (x * y).sum(axis=0) / (np.sqrt((x ** 2).sum(axis=0) * (y ** 2).sum(axis=0)) + 1e-9)
        v = float(np.mean(c))
        if v > best:
            best, best_lag = v, lag
    return max(best, 0.0), best_lag * hop / SR


def blocks_rms(x):
    n = len(x) // BLOCK
    return np.sqrt(np.mean(x[: n * BLOCK].reshape(n, BLOCK) ** 2, axis=1)) if n else np.zeros(0)


def analyze(mic=None, system=None, vad=None):
    """Metrics for one or both sources (float32 16 kHz arrays)."""
    out = {}
    probs = {}
    for name, x in (("mic", mic), ("system", system)):
        if x is None or len(x) < BLOCK:
            continue
        r = blocks_rms(x)
        m = {"seconds": round(len(x) / SR, 1), "peak_dbfs": round(_db(np.abs(x).max()), 1),
             "clipping_pct": round(100 * float(np.mean(np.abs(x) >= 0.99)), 3)}
        if vad is not None:
            p = vad.probs(x)
            probs[name] = p[: len(r)]
            sp = probs[name] >= 0.5
            m["speech_pct"] = round(100 * float(sp.mean()), 1)
            m["speech_level_dbfs"] = round(_db(np.sqrt(np.mean(r[sp] ** 2))) if sp.any() else -120.0, 1)
            m["noise_floor_dbfs"] = round(_db(np.sqrt(np.mean(r[~sp] ** 2))) if (~sp).any() else -120.0, 1)
            m["snr_db"] = round(m["speech_level_dbfs"] - m["noise_floor_dbfs"], 1) if sp.any() and (~sp).any() else None
        else:
            m["level_dbfs"] = round(_db(np.sqrt(np.mean(r ** 2))), 1)
        out[name] = m
    if "mic" in probs and "system" in probs:
        k = min(len(probs["mic"]), len(probs["system"]))
        both = (probs["mic"][:k] >= 0.5) & (probs["system"][:k] >= 0.5)
        out["overlap_pct"] = round(100 * float(both.mean()), 1)
    if mic is not None and system is not None:
        # echo in 4 s windows where the system is playing speech
        scores = []
        for i in range(0, min(len(mic), len(system)) - 4 * SR + 1, 2 * SR):
            s = system[i:i + 4 * SR]
            if np.sqrt(np.mean(s ** 2)) > 0.003:
                scores.append(echo_score(mic[i:i + 4 * SR], s))
        if scores:
            best = max(scores)
            out["echo"] = {"score": round(best[0], 3), "delay_ms": round(1000 * best[1]), "mic_hears_speakers":
                           bool(best[0] >= ECHO_THRESHOLD)}
    out["advice"] = advice(out)
    return out


# Calibrated with benchmarks/echo_calibrate.py (real speech through simulated loudspeaker + room): echo alone
# >= 0.3 in 96-98% of cases; unrelated speech >= 0.3 in 2% (2 s windows) / 0% (4-8 s windows).
ECHO_THRESHOLD = 0.3
ECHO_DROP = 0.6          # this strong: the mic line is the meeting audio itself (duplicate) - dropped


def advice(m):
    tips = []
    mic = m.get("mic") or {}
    if mic.get("clipping_pct", 0) > 0.05:
        tips.append("Microphone is clipping (too loud): lower the mic level in Windows sound settings.")
    if mic.get("speech_level_dbfs") is not None and mic.get("speech_pct", 0) > 5 and mic["speech_level_dbfs"] < -40:
        tips.append("Your voice is very quiet on the microphone: move closer or use a headset mic.")
    if mic.get("snr_db") is not None and mic["snr_db"] < 15:
        tips.append("Noisy microphone (speech only %.0f dB above the background): use a headset / close-talk mic."
                    % mic["snr_db"])
    if (m.get("echo") or {}).get("mic_hears_speakers"):
        tips.append("The microphone hears the speakers (echo): use headphones. Duplicate lines are filtered, but "
                    "your own words spoken over the meeting audio can be lost.")
    if m.get("overlap_pct", 0) > 20:
        tips.append("The microphone and the meeting audio often have speech at the same time.")
    if not tips:
        tips.append("No problems found.")
    return tips


def save_report(path, metrics):
    Path(path).write_text(json.dumps(metrics, indent=1), encoding="utf-8")


def record_sources(seconds, sources=("mic", "system"), devices=None, info=None):
    """Record the raw audio of each source at the same time (same capture code as captions). -> {source: array}.
    info (dict, optional) receives per source: device name, native rate / channels, fallback warning, dropouts."""
    import audio_capture
    devices = devices or {}
    got = {s: [] for s in sources}
    t0 = time.time()
    streams = [audio_capture.SourceStream(s, lambda *a: None, lambda: time.time() - t0, None,
                                          [got[s].append], devices.get(s)) for s in sources]
    for st in streams:
        st.start()
    time.sleep(seconds)
    for st in streams:
        st.stop()
    for st in streams:
        st.join(timeout=3)
    if info is not None:
        for st in streams:
            info[st.source] = dict(st.device_info, dropouts=st.dropouts)
    errors = [st.error for st in streams if st.error]
    return {s: (np.concatenate(v) if v else np.zeros(0, np.float32)) for s, v in got.items()}, errors


def source_metrics(x, vad=None):
    """Level / noise / clipping / speech metrics of one recording (used per source and per microphone)."""
    r = blocks_rms(x)
    m = {"seconds": round(len(x) / SR, 1), "peak_dbfs": round(_db(np.abs(x).max()) if len(x) else -120.0, 1),
         "clipping_pct": round(100 * float(np.mean(np.abs(x) >= 0.99)) if len(x) else 0.0, 3)}
    if not len(x) or float(np.abs(x).max()) == 0.0:
        # exact digital zeros: no real microphone is that quiet - the device delivered no signal
        m["no_signal"] = "no signal: the device sent pure silence (muted, used by another app, or blocked in " \
                         "Windows Settings > Privacy > Microphone)"
        return m
    if vad is not None and len(r):
        sp = vad.probs(x)[: len(r)] >= 0.5
        m["speech_pct"] = round(100 * float(sp.mean()), 1)
        m["speech_level_dbfs"] = round(_db(np.sqrt(np.mean(r[sp] ** 2))), 1) if sp.any() else None
        m["noise_floor_dbfs"] = round(_db(np.sqrt(np.mean(r[~sp] ** 2))), 1) if (~sp).any() else None
        m["snr_db"] = round(m["speech_level_dbfs"] - m["noise_floor_dbfs"], 1) \
            if m["speech_level_dbfs"] is not None and m["noise_floor_dbfs"] is not None else None
    return m


def compare_mics(seconds, vad=None, transcribe=None):
    """Record ALL microphones at the same time (same moment, same room) -> metrics + recognised text per mic."""
    import threading as _t
    import soundcard as sc
    import audio_fix  # noqa: F401
    mics = sc.all_microphones()
    data, errors = {}, []

    def rec(m):
        try:
            with m.recorder(samplerate=SR, channels=1, blocksize=8000) as r:
                data[m.name] = r.record(numframes=int(seconds * SR))[:, 0].astype(np.float32)
        except Exception as e:
            errors.append(f"{m.name}: {e}")
    threads = [_t.Thread(target=rec, args=(m,)) for m in mics]
    for th in threads:
        th.start()
    for th in threads:
        th.join(seconds + 10)
    default = sc.default_microphone().name
    out = {}
    for name, x in data.items():
        m = source_metrics(x, vad)
        m["windows_default"] = name == default
        if transcribe is not None and len(x):
            try:
                m["recognised"] = transcribe(x, "mic")
            except Exception as e:
                m["recognised"] = f"(not recognised: {e})"
        out[name] = m
    return out, errors


def isolation(me, nearby):
    """Per microphone: how much louder the user's voice is than a nearby voice (dB), from the two scenarios.
    Higher = the microphone hears you and not the room. -> ({mic: dB}, best mic or None)"""
    iso = {}
    for name in me:
        if (me.get(name) or {}).get("no_signal") or (nearby.get(name) or {}).get("no_signal"):
            continue                                    # a silent device is never recommended
        a = (me.get(name) or {}).get("speech_level_dbfs")
        b = (nearby.get(name) or {}).get("speech_level_dbfs")
        if a is not None:
            iso[name] = round(a - b, 1) if b is not None else None   # None: nearby voice not heard at all
    ranked = sorted(iso, key=lambda k: (iso[k] is None, -(iso[k] or 0)))
    # a mic that did not hear the nearby voice at all is best; otherwise the largest difference
    best = next((k for k in iso if iso[k] is None), None) or (ranked[0] if ranked else None)
    return iso, best


SCENARIOS = {
    "system": "Meeting audio only: play the meeting / a video, stay quiet",
    "mic": "Microphone only: speak normally, nothing playing",
    "both": "Both: meeting audio playing while you speak",
    "background": "Nearby person speaking (you quiet, nothing playing)",
    "overlap": "You and a nearby person speaking at the same time",
    "echo": "Meeting audio on the loudspeakers (no headphones), you quiet",
}


def run_check(scenario, seconds, out_dir, vad=None, devices=None, transcribe=None):
    """Audio check: record, save WAVs + report, return metrics with advice, the devices really used (name,
    native format, dropouts) and what the recogniser made of each source."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    info = {}
    audio, errors = record_sources(seconds, devices=devices, info=info)
    out_dir = Path(out_dir)
    files = []
    for src, x in audio.items():
        if len(x):
            w = WavWriter(out_dir / f"{stamp}_{scenario}_{src}.wav")
            w.write(x)
            w.close()
            files.append(w.path.name)
    m = analyze(audio.get("mic"), audio.get("system"), vad)
    m["devices"] = info
    for src, x in audio.items():
        if len(x) and float(np.abs(x).max()) == 0.0:
            m["advice"].insert(0, f"{src}: no signal - the device sent pure silence (muted, used by another app, or "
                                  f"blocked in Windows Settings > Privacy > Microphone).")
    for src, d in info.items():
        if d.get("dropouts"):
            m["advice"].insert(0, f"{src}: audio was lost {d['dropouts']} times (PC too busy) - close heavy programs.")
        if d.get("warning"):
            m["advice"].insert(0, f"{src}: {d['warning']}")
    if transcribe is not None:
        m["recognised"] = {}
        for src, x in audio.items():
            if len(x) and (m.get(src) or {}).get("speech_pct", 0) > 2:
                try:
                    m["recognised"][src] = transcribe(x, src)
                except Exception as e:
                    m["recognised"][src] = f"(not recognised: {e})"
    m.update({"scenario": scenario, "description": SCENARIOS.get(scenario, ""), "files": files, "errors": errors,
              "folder": str(out_dir)})
    save_report(out_dir / f"{stamp}_{scenario}_report.json", m)
    return m
