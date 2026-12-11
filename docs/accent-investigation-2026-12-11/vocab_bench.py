"""Can custom vocabulary repair accent errors, and does it damage Tamil?  (Kili = the app's engine for en/ta)
A. Indian-accented English (EdAcc): words Kili got WRONG are given as custom words ("oracle vocabulary": the best
   case, the user knows exactly which words will be said). Measured: how many come back, WER, false insertions.
B. The same list + the app's default technical words on Tamil (MILE) and the switch set: does an English vocabulary
   change Tamil output (CER) or insert English words into Tamil speech?"""
import difflib, json, re, sys, time
from pathlib import Path

PROJECT = Path(r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions")
sys.path.insert(0, str(PROJECT / "benchmarks")); sys.path.insert(0, str(PROJECT / "backend"))
from bench_utils import error_counts, load_wav, normalize, rates, read_manifest  # noqa: E402
import config, parakeet  # noqa: E402
from context_bias import parse_custom_words  # noqa: E402

m = parakeet.ParakeetONNX(PROJECT / "models" / "kili")
STOP = set("the a an and or but to of in on for with is are was were be it this that i you we they he she so um uh "
           "like yeah okay ok know just have has had do did not no yes what there here then".split())


def subs(ref, hyp):
    r, h = normalize(ref).split(), normalize(hyp).split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
        if op == "replace":
            out += [(a, " ".join(h[j1:j2])) for a in r[i1:i2]]
    return out


def run(set_name, words):
    items = read_manifest(PROJECT / "benchmarks" / "data" / set_name / "manifest.jsonl")
    tot0, tot1, rows, t_plain, t_bias = {}, {}, [], 0.0, 0.0
    for it in items:
        lang = "ta" if it.get("language") != "en" else "en"
        enc = m.encode(load_wav(it["audio_path"]))
        t = time.perf_counter(); r0 = m.decode(enc, hotwords=[]); t_plain += time.perf_counter() - t
        t = time.perf_counter(); r1 = m.decode(enc, hotwords=words); t_bias += time.perf_counter() - t
        c0, c1 = error_counts(it["reference"], r0["text"], lang), error_counts(it["reference"], r1["text"], lang)
        for k in c0:
            tot0[k] = tot0.get(k, 0) + c0[k]; tot1[k] = tot1.get(k, 0) + c1[k]
        rows.append({"ref": it["reference"], "plain": r0["text"], "biased": r1["text"], "boosted": r1.get("boosted")})
    return rates(tot0), rates(tot1), rows, round(t_plain, 2), round(t_bias, 2)


# A. oracle vocabulary from Kili's own substitutions on EdAcc
items = read_manifest(PROJECT / "benchmarks" / "data" / "edacc_indian" / "manifest.jsonl")
wrong = []
for it in items:
    r = m.decode(m.encode(load_wav(it["audio_path"])), hotwords=[])
    wrong += [(a, b) for a, b in subs(it["reference"], r["text"]) if a not in STOP and len(a) >= 3]
oracle = sorted({a for a, _ in wrong})
out = {"substitutions_content_words": wrong, "oracle_vocabulary": oracle}
w0, w1, rows, tp, tb = run("edacc_indian", oracle)
back = []
for row in rows:
    p, b = set(normalize(row["plain"]).split()), set(normalize(row["biased"]).split())
    ref = set(normalize(row["ref"]).split())
    back += [w for w in oracle if w in ref and w in b and w not in p]
false = sum(1 for row in rows for w in oracle
            if w in normalize(row["biased"]).split() and w not in normalize(row["ref"]).split()
            and w not in normalize(row["plain"]).split())
out["A_edacc"] = {"plain": w0, "with_oracle_vocab": w1, "recovered_words": back, "new_false_insertions": false,
                  "decode_s_plain": tp, "decode_s_biased": tb,
                  "changed": [r for r in rows if r["plain"] != r["biased"]]}
# B. English vocabulary on Tamil speech
vocab = parse_custom_words(config.DEFAULTS["custom_words"]) + oracle + ["hacker", "server", "routing", "parameter",
                                                                       "group", "bridge", "coverage", "deploy"]
for s in ("mile_tamil", "switch_ta_en"):
    a, b, rows, tp, tb = run(s, vocab)
    out[f"B_{s}"] = {"vocab_size": len(vocab), "plain": a, "with_vocab": b, "decode_s_plain": tp, "decode_s_biased": tb,
                     "changed": [r for r in rows if r["plain"] != r["biased"]]}
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: (v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "changed"})
                  for k, v in out.items() if k != "substitutions_content_words"}, ensure_ascii=False, indent=1))
