"""Speech recognition benchmark for Live Captions.

Utterance mode: every clip of a manifest is recognised on its own with one engine:
    python benchmarks/run_benchmark.py --set ami_ihm --engine kili
    python benchmarks/run_benchmark.py --set mucs_hindi --engine indic:hi
    python benchmarks/run_benchmark.py --set ami_ihm --engine whisper:large-v3-turbo --lang auto
    python benchmarks/run_benchmark.py --set mile_tamil --engine app --app-language auto
"app" = the application's own recognition path (model routing, voice check, filters) for one utterance.
--backend selects which source tree to test (e.g. a git worktree of the original version), so the original and
improved versions are measured with identical audio, references, normalisation and scoring.

Your own recordings: put WAV files + manifest.jsonl ({"audio", "reference", "language", "category"} per line)
in a folder and pass --manifest path/to/manifest.jsonl.

Reported: WER, CER, substitutions / deletions / insertions, language-ID accuracy (where the engine reports a
language), mean processing time per clip, real-time factor (processing time / audio time).
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from bench_utils import SR, error_counts, load_wav, rates, read_manifest  # noqa: E402

PROJECT = HERE.parent


def make_engine(spec, backend, models, app_language="auto", app_settings=None):
    sys.path.insert(0, str(backend))
    if spec == "kili":
        import parakeet
        m = parakeet.ParakeetONNX(models / "kili")
        return lambda a, lang: m.decode(m.encode(a))
    if spec.startswith("indic:"):
        import indic
        m = indic.IndicCTC(models / "indic", spec.split(":")[1])
        return lambda a, lang: m.decode(m.encode(a))
    if spec.startswith("whisper:"):
        from whisper_onnx import WhisperONNX
        m = WhisperONNX(models / f"whisper-{spec.split(':')[1]}")
        return lambda a, lang: m.decode(m.encode(a), language=None if lang in (None, "auto") else lang)
    if spec == "app":
        import config
        settings = dict(config.DEFAULTS)
        settings.update(app_settings or {})
        settings["language"] = app_language
        import session as session_mod
        from whisper_onnx import WhisperONNX
        s = session_mod.Session(lambda m: None, lambda: settings)
        s.load_model()
        if hasattr(s, "_prepare_engine"):
            s._prepare_engine(app_language)
            s._eng_ready.wait()

        def run(a, lang):
            if hasattr(s, "recognize"):                      # v1.1: one public entry point (segments come from
                return s.recognize(a, source="system")       # the streaming VAD, so no second VAD gate here)
            if s.vad is not None and not s.vad.has_speech(a):    # v1.0: VAD gate, transcribe, junk filter
                return {"text": "", "language": None, "dropped": "vad"}
            r = s._transcribe(a)
            if WhisperONNX.is_junk(r):
                return {**r, "text": "", "dropped": "junk"}
            return r
        return run
    raise SystemExit(f"unknown engine {spec}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", help="name of a folder in benchmarks/data")
    ap.add_argument("--manifest", help="path to a manifest.jsonl (instead of --set)")
    ap.add_argument("--engine", required=True, help="kili | indic:<lang> | whisper:<size> | app")
    ap.add_argument("--lang", default="ref", help="language given to Whisper: ref (from manifest) | auto")
    ap.add_argument("--app-language", default="auto", help="language box value for --engine app")
    ap.add_argument("--app-settings", default="{}", help="JSON settings overrides for --engine app")
    ap.add_argument("--backend", default=str(PROJECT / "backend"), help="backend source folder to test")
    ap.add_argument("--models", default=str(PROJECT / "models"))
    ap.add_argument("--label", default="", help="name for this run in the results (e.g. original / improved)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--show", type=int, default=3, help="print this many example transcripts")
    a = ap.parse_args()

    manifest = Path(a.manifest) if a.manifest else HERE / "data" / a.set / "manifest.jsonl"
    items = read_manifest(manifest)[: a.limit or None]
    run = make_engine(a.engine, Path(a.backend), Path(a.models), a.app_language, json.loads(a.app_settings))
    run(np.zeros(SR, np.float32), "en")                     # warm-up

    tot = {"ref_words": 0, "sub": 0, "del": 0, "ins": 0, "ref_chars": 0, "c_sub": 0, "c_del": 0, "c_ins": 0}
    per, proc, dur, lid_ok, lid_n = [], 0.0, 0.0, 0, 0
    for it in items:
        x = load_wav(it["audio_path"])
        lang = it["language"] if a.lang == "ref" else "auto"
        t0 = time.perf_counter()
        r = run(x, lang if "+" not in lang else "auto")
        dt = time.perf_counter() - t0
        proc += dt
        dur += len(x) / SR
        c = error_counts(it["reference"], r.get("text", ""), it["language"].split("+")[0])
        for k in tot:
            tot[k] += c[k]
        if r.get("language") and "+" not in it["language"]:
            lid_n += 1
            lid_ok += r["language"] == it["language"]
        w, ch = rates(c)
        per.append({"audio": it["audio"], "reference": it["reference"], "hypothesis": r.get("text", ""),
                    "language_ref": it["language"], "language_hyp": r.get("language"), "wer": round(w, 4),
                    "cer": round(ch, 4), "seconds": round(dt, 3), "audio_seconds": round(len(x) / SR, 2), **c})
    wer, cer = rates(tot)
    summary = {
        "label": a.label, "set": a.set or str(manifest), "engine": a.engine, "lang_mode": a.lang,
        "app_language": a.app_language if a.engine == "app" else None, "backend": a.backend,
        "clips": len(items), "audio_minutes": round(dur / 60, 2),
        "WER": round(wer * 100, 2), "CER": round(cer * 100, 2),
        "substitutions": tot["sub"], "deletions": tot["del"], "insertions": tot["ins"], "ref_words": tot["ref_words"],
        "LID_accuracy": round(100 * lid_ok / lid_n, 1) if lid_n else None,
        "sec_per_clip": round(proc / max(1, len(items)), 3), "RTF": round(proc / max(dur, 1e-9), 4),
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.label or 'run'}_{(a.set or manifest.parent.name)}_{a.engine.replace(':', '-')}_{a.lang}" + \
        (f"_{a.app_language}" if a.engine == "app" else "")
    (out / f"{tag}.json").write_text(json.dumps({"summary": summary, "clips": per}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    for p in sorted(per, key=lambda p: -p["wer"])[: a.show]:
        print(f"  REF: {p['reference'][:150]}\n  HYP: {p['hypothesis'][:150]}  (WER {p['wer']*100:.0f}%)")


if __name__ == "__main__":
    main()
