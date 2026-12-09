"""Stream simulation: real clips joined into one continuous stream with pauses, fed through the application's
own audio segmentation (SourceStream) and caption pipeline (Session._final) with a simulated clock.

Shows what segmentation does to accuracy: compare "stream WER" (app-cut audio) with "oracle WER" (each clip
recognised whole). Works with any backend version (--backend), so original and improved are compared on the
identical stream.

    python benchmarks/stream_sim.py --set ami_ihm --clips 20 --backend <folder>
    python benchmarks/stream_sim.py --set ami_ihm --quiet 0.1      (every 3rd clip at 10% volume: far/quiet mic)
"""
import argparse
import importlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CONSTS = []
sys.path.insert(0, str(HERE))
from bench_utils import SR, error_counts, load_wav, rates, read_manifest  # noqa: E402


def build_stream(items, n, quiet, seed=3):
    rnd = random.Random(seed)
    parts, refs, spans, t = [], [], [], 0
    lead = np.zeros(int(1.0 * SR), np.float32)
    parts.append(lead)
    t += len(lead)
    for i, it in enumerate(items[:n]):
        x = load_wav(it["audio_path"])
        if quiet and i % 3 == 2:
            x = x * quiet
        parts.append(x)
        spans.append((t / SR, (t + len(x)) / SR))
        refs.append(it["reference"])
        t += len(x)
        gap = rnd.choice([0.35, 0.5, 0.8, 1.2, 2.0])           # natural pauses between sentences / speakers
        noise = (np.random.default_rng(i).standard_normal(int(gap * SR)) * 0.0008).astype(np.float32)
        parts.append(noise)
        t += len(noise)
    parts.append(np.zeros(int(1.5 * SR), np.float32))
    return np.concatenate(parts), refs, spans


def run(backend, set_name, n, quiet, language, block=None):
    sys.path.insert(0, str(backend))
    for mod in ("config", "audio_capture", "session", "vad", "parakeet", "indic", "whisper_onnx", "speakers"):
        sys.modules.pop(mod, None)
    import config
    audio_capture = importlib.import_module("audio_capture")
    session_mod = importlib.import_module("session")
    for kv in CONSTS:                 # experiments: --const TURN_MAX_S=15 / --const audio_capture.KEEP_TAIL_S=0.5
        k, v = kv.split("=")
        mod, k = (audio_capture, k.split(".", 1)[1]) if k.startswith("audio_capture.") else (session_mod, k)
        setattr(mod, k, type(getattr(mod, k))(float(v)))
    settings = dict(config.DEFAULTS)
    settings.update({"language": language, "speaker_names": False, "source": "system"})
    items = read_manifest(HERE / "data" / set_name / "manifest.jsonl")
    stream, refs, spans = build_stream(items, n, quiet)

    events = []
    s = session_mod.Session(lambda m: events.append(m), lambda: settings)
    s.load_model()
    if hasattr(s, "_prepare_engine"):
        s._prepare_engine(language)
        s._eng_ready.wait()
    # minimal "started" state without opening real audio devices
    s.meeting = {"id": "sim", "lines": [], "speakers": {}, "settings": {}, "title": "sim", "started_at": "", "duration": ""}
    s.tracker, s._diarize, s._last_sid, s._pending_bookmark, s._last_lang = None, set(), {}, False, None
    s.running = True
    if hasattr(s, "_reset_turns"):
        s._reset_turns()

    clock = {"t": 0.0}
    segs = []

    proc = []

    def on_utt(source, audio, t0, *rest):
        segs.append((t0, clock["t"], len(audio) / SR))
        w0 = time.perf_counter()
        if hasattr(s, "process_utterance"):               # v1.1: (source, audio, t_start, t_end, speech_s)
            s.process_utterance(source, audio, t0, *rest)
        else:                                             # v1.0: (source, audio, t_start) + end = now
            s._final(source, audio, t0, clock["t"])
        proc.append(time.perf_counter() - w0)

    vad = s.vad.stream() if (s.vad is not None and hasattr(s.vad, "stream")) else None
    st = audio_capture.SourceStream("system", on_utt, lambda: clock["t"], *([vad] if vad else []))
    blk = block or getattr(audio_capture, "BLOCK", 480)
    for i in range(0, len(stream) - blk + 1, blk):
        st._process(stream[i:i + blk].astype(np.float32))
        clock["t"] = (i + blk) / SR
    st._flush()
    if hasattr(s, "flush_turns"):
        s.flush_turns()

    lines = [l for l in s.meeting["lines"] if l.get("type") == "caption"]
    hyp = " ".join(l["text"] for l in lines)
    ref = " ".join(refs)
    lang = items[0]["language"]
    c = error_counts(ref, hyp, lang)
    wer, cer = rates(c)
    frag = sum(1 for l in lines if len(l["text"].split()) <= 2)
    return {"backend": str(backend), "set": set_name, "clips": len(refs), "quiet": quiet,
            "segments": len(segs), "lines": len(lines), "short_lines(<=2 words)": frag,
            "stream_WER": round(wer * 100, 2), "stream_CER": round(cer * 100, 2),
            "sub": c["sub"], "del": c["del"], "ins": c["ins"], "ref_words": c["ref_words"],
            # processing time per finished utterance (caption appears this long after the end-of-speech pause)
            "proc_mean_s": round(float(np.mean(proc)), 3) if proc else None,
            "proc_p95_s": round(float(np.percentile(proc, 95)), 3) if proc else None,
            "sample_lines": [l["text"] for l in lines[:6]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="ami_ihm")
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--quiet", type=float, default=0.0)
    ap.add_argument("--language", default="auto")
    ap.add_argument("--backend", default=str(HERE.parent / "backend"))
    ap.add_argument("--label", default="")
    ap.add_argument("--const", action="append", default=[], help="override a session constant, e.g. TURN_MAX_S=15")
    a = ap.parse_args()
    CONSTS.extend(a.const)
    r = run(Path(a.backend), a.set, a.clips, a.quiet, a.language)
    r["label"] = a.label
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"stream_{a.label or 'run'}_{a.set}_{a.language}_q{a.quiet}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1),
                                                                         encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
