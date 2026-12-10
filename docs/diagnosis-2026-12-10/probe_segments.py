"""Diagnostic only (no app code changed): at which stage are words lost?
A) model on fixed 8 s windows (no VAD, no joining)
B) the app's VAD utterances recognised one by one (no line joining)
C) full pipeline (VAD + line joining), as live
D) full pipeline with line joining switched off (constant patched in this process only)
usage: python probe_segments.py <wav> <reference.txt> [en|ta]"""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions\benchmarks")
sys.path.insert(0, r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions\backend")
from bench_utils import SR, load_wav, error_counts, rates  # noqa: E402
import config, session as S, audio_capture  # noqa: E402
import os
if os.environ.get("PROBE_DIGITAL_SILENCE"):      # experiment only: patched in this process, app code unchanged
    audio_capture.DIGITAL_SILENCE = float(os.environ["PROBE_DIGITAL_SILENCE"])
    print("DIGITAL_SILENCE patched to", audio_capture.DIGITAL_SILENCE)

wav, refp = sys.argv[1], Path(sys.argv[2])
lang = sys.argv[3] if len(sys.argv) > 3 else "en"
ref = " ".join(m.group(2) for m in (re.match(r"^\s*(Speaker\s*\w+:|பேச்சாளர்\s*\d+:|\[\d\d:\d\d:\d\d\])\s*(.*)$", l)
               for l in refp.read_text(encoding="utf-8").splitlines()) if m)
GAIN = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
VIA44K = len(sys.argv) > 5 and sys.argv[5] == "via44k"
x = load_wav(wav) * GAIN
if VIA44K:                                       # the live path: Windows plays 44.1 kHz stereo, app resamples to 16 kHz
    from bench_utils import resample
    x = resample(resample(x, SR, 44100), 44100, SR).astype(np.float32)
print(f"gain {GAIN}  via44k {VIA44K}  rms {float(np.sqrt(np.mean(x**2))):.4f}")
settings = dict(config.DEFAULTS); settings.update({"language": "auto", "speaker_names": False, "source": "system",
                                                   "verify": False})
s = S.Session(lambda m: None, lambda: settings)
s.load_model(); s._prepare_engine("auto"); s._eng_ready.wait()

def fresh():
    s.meeting = {"id": "probe", "lines": [], "speakers": {}, "settings": settings}
    s.running = True
    s._reset_turns() if hasattr(s, "_reset_turns") else None

def rec(a):
    return s.recognize(a, "system")["text"]

def run_stream(on_utt):
    sim = {"t": 0.0}
    st = audio_capture.SourceStream("system", on_utt, lambda: sim["t"], s.vad.stream())
    for i in range(0, len(x) - 512 + 1, 512):
        sim["t"] = (i + 512) / SR
        st._process(x[i:i + 512].astype(np.float32))
    st._flush()

def report(name, hyp):
    c = error_counts(ref, hyp, lang)
    w, ch = rates(c)
    print(f"{name}: WER {w:.1%} CER {ch:.1%}  S/D/I {c['sub']}/{c['del']}/{c['ins']}  ({c['ref_words']} ref words)")

fresh()
report("A fixed 8 s windows      ", " ".join(rec(x[i:i + 8 * SR]) for i in range(0, len(x), 8 * SR)))

utts = []
run_stream(lambda src, au, t0, t1, sp: utts.append((t0, t1, au)))
fresh()
texts = [rec(u[2]) for u in utts]
report("B VAD utterances alone   ", " ".join(texts))

fresh(); s.clock = lambda: 0.0
run_stream(lambda src, au, t0, t1, sp: s.process_utterance(src, au, t0, t1, sp)); s.flush_turns()
report("C full pipeline (joining)", " ".join(l["text"] for l in s.meeting["lines"] if l.get("type") == "caption"))

S.TURN_GAP_S = -1.0
fresh()
run_stream(lambda src, au, t0, t1, sp: s.process_utterance(src, au, t0, t1, sp)); s.flush_turns()
report("D pipeline, no joining   ", " ".join(l["text"] for l in s.meeting["lines"] if l.get("type") == "caption"))

print(f"\n{len(utts)} VAD utterances:")
for (t0, t1, au), t in zip(utts, texts):
    print(f"  {t0:6.2f}-{t1:6.2f} ({t1 - t0:4.1f}s)  {t}")
