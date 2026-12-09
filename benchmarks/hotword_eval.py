"""Custom vocabulary evaluation for the Parakeet (Kili) engine: same audio decoded without and with custom words.

    python benchmarks/hotword_eval.py synthetic_tech ami_ihm earnings22

term recall  = custom words in the reference that appear in the output
false terms  = custom words in the output that are NOT in the reference (forced insertions)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import error_counts, load_wav, rates, read_manifest  # noqa: E402
import parakeet  # noqa: E402

TERMS = ["MT5", "MetaTrader", "PostgreSQL", "Python", "API", "Redis", "WebSocket", "Kubernetes", "Forex",
         "Leverage", "Margin", "Liquidity", "Commission", "Withdrawal", "Deposit"]


def terms_in(text):
    low = re.findall(r"[a-z0-9]+", text.lower())
    joined = " " + " ".join(low) + " "
    return [t for t in TERMS if f" {t.lower()} " in joined]


def main():
    m = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    for set_name in sys.argv[1:] or ["synthetic_tech"]:
        items = read_manifest(HERE / "data" / set_name / "manifest.jsonl")
        stats = {}
        for mode in ("off", "on"):
            words = TERMS if mode == "on" else []
            m.set_hotwords(words)
            tot = {"ref_words": 0, "sub": 0, "del": 0, "ins": 0, "ref_chars": 0, "c_sub": 0, "c_del": 0, "c_ins": 0}
            hit = want = false = 0
            examples = []
            for it in items:
                r = m.decode(m.encode(load_wav(it["audio_path"])))
                c = error_counts(it["reference"], r["text"])
                for k in tot:
                    tot[k] += c[k]
                ref_t, hyp_t = terms_in(it["reference"]), terms_in(r["text"])
                want += len(ref_t)
                hit += sum(1 for t in ref_t if t in hyp_t)
                false += sum(1 for t in hyp_t if t not in ref_t)
                if mode == "on" and r.get("boosted"):
                    examples.append((it["reference"], r.get("raw_text", ""), r["text"]))
                missed = [t for t in ref_t if t not in hyp_t]
                if mode == "on" and missed:
                    print(f"   missed {missed}: {r['text']}")
            stats[mode] = (rates(tot)[0] * 100, hit, want, false, examples)
        for mode in ("off", "on"):
            wer, hit, want, false, _ = stats[mode]
            print(f"{set_name:16s} custom words {mode:3s}: WER {wer:5.1f}%  term recall {hit}/{want}  false terms {false}")
        for ref, raw, boosted in stats["on"][4][:6]:
            print(f"   REF: {ref}\n   RAW: {raw}\n   NEW: {boosted}")


if __name__ == "__main__":
    main()
