"""Second-pass verification on real speech: collects every candidate correction with its evidence, then
evaluates thresholds honestly (tuned on even clips = dev, reported on odd clips = test).

    python benchmarks/verify_eval.py collect ami_ihm earnings22 edacc_indian synthetic_phrases synthetic_tech
    python benchmarks/verify_eval.py report
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import error_counts, load_wav, read_manifest  # noqa: E402

CACHE = HERE / "results" / "verify_candidates.json"


def errs(ref, words):
    c = error_counts(ref, " ".join(words))
    return c["sub"] + c["del"] + c["ins"], c["ref_words"]


def collect(sets):
    import parakeet
    import verify
    from whisper_onnx import WhisperONNX
    k = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    w = WhisperONNX(HERE.parent / "models" / "whisper-large-v3-turbo")
    v = verify.Verifier(k, w)
    data = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    for s in sets:
        rows = []
        for idx, it in enumerate(read_manifest(HERE / "data" / s / "manifest.jsonl")):
            a = load_wav(it["audio_path"])
            f, n = k.encode(a)
            kres = k.decode((f, n))
            t0 = time.perf_counter()
            r = v.verify(a, kres, context="", enc=(f, n), collect=True)
            dt = time.perf_counter() - t0
            words = [x[0] for x in kres["words"]]
            base_e, nref = errs(it["reference"], words)
            cands = []
            for c in (r or {}).get("checked", []):
                ww = words[:c["i1"]] + c["to"].split() + words[c["i2"]:]
                cands.append({**c, "gain": base_e - errs(it["reference"], ww)[0]})
            rows.append({"idx": idx, "ref": it["reference"], "first_pass": " ".join(words), "base_err": base_e,
                         "ref_words": nref, "verified": r is not None, "seconds": round(dt, 2),
                         "alternative": (r or {}).get("alternative"), "candidates": cands})
            print(f"{s} {idx}: verified={r is not None} cands={len(cands)} {dt:.1f}s", flush=True)
        data[s] = rows
        CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def apply(rows, wm, km):
    e = n = fixed = broke = changed = 0
    for r in rows:
        acc = [c for c in r["candidates"] if c["dw"] >= wm and c["dk"] >= -km and c["dk"] + c["dw"] > 0]
        e += r["base_err"] - sum(c["gain"] for c in acc)    # regions are disjoint: gains add up
        n += r["ref_words"]
        fixed += sum(1 for c in acc if c["gain"] > 0)
        broke += sum(1 for c in acc if c["gain"] < 0)
        changed += len(acc)
    return e, n, fixed, broke, changed


def report():
    data = json.loads(CACHE.read_text(encoding="utf-8"))
    real = [s for s in data if not s.startswith("synthetic")]
    dev = [r for s in real for r in data[s] if r["idx"] % 2 == 0]
    test = [r for s in real for r in data[s] if r["idx"] % 2 == 1]
    best = None
    for wm in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
        for km in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0):
            e, n, fx, br, ch = apply(dev, wm, km)
            score = (e, br)
            if best is None or score < best[0]:
                best = (score, wm, km)
    _, wm, km = best
    print(f"thresholds chosen on dev (even clips): W_MARGIN={wm} K_MARGIN={km}")
    for name, rows in [("dev (even clips, real)", dev), ("TEST (odd clips, real)", test)] + \
            [(s, data[s]) for s in data]:
        base = sum(r["base_err"] for r in rows)
        n = sum(r["ref_words"] for r in rows)
        e, _, fx, br, ch = apply(rows, wm, km)
        ver = sum(r["verified"] for r in rows)
        secs = [r["seconds"] for r in rows if r["verified"]]
        print(f"{name:26s} WER {100 * base / n:5.2f}% -> {100 * e / n:5.2f}%   corrections {ch} (fixed {fx}, "
              f"made worse {br})   clips verified {ver}/{len(rows)}   {sum(secs) / max(1, len(secs)):.1f}s each")
    for s in data:
        for r in data[s]:
            for c in r["candidates"]:
                if c["dw"] >= wm and c["dk"] >= -km and c["dk"] + c["dw"] > 0:
                    mark = "FIXED" if c["gain"] > 0 else "WORSE" if c["gain"] < 0 else "same"
                    print(f"  [{mark}] {s}: '{c['from']}' -> '{c['to']}' (dk {c['dk']}, dw {c['dw']})")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2:])
    else:
        report()
