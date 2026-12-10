import json, sys, statistics as st
M = json.load(open(sys.argv[1], encoding="utf-8"))
L = [l for l in M["lines"] if l.get("type") == "caption"]
SEG = [("Test 1 system-audio benchmark (0-356 s)", 0, 356), ("Test 2 mic only (356-1197 s)", 356, 1197),
       ("Test 3 system + mic (1197-1430 s)", 1197, 1430)]
for name, a, b in SEG:
    print("==", name)
    for src in ("system", "mic"):
        ls = [l for l in L if a <= l["t"] < b and l["source"] == src]
        if not ls:
            print(f"  {src}: no lines"); continue
        dur = [l["t_end"] - l["t"] for l in ls]
        after_end = [l["shown_at"] - l["t_end"] for l in ls if l["shown_at"] >= l["t_end"]]
        from_start = [l["shown_at"] - l["t"] for l in ls]
        langs = {}
        for l in ls: langs[l["language"]] = langs.get(l["language"], 0) + 1
        flags = {k: sum(1 for l in ls if l.get(k)) for k in ("language_doubt", "echo", "nearby", "overlap")}
        spk = {}
        for l in ls: spk[l["speaker"]] = spk.get(l["speaker"], 0) + 1
        print(f"  {src}: {len(ls)} lines, {sum(dur):.0f}s captioned; line length median {st.median(dur):.1f}s max {max(dur):.1f}s; "
              f">=20s: {sum(d >= 20 for d in dur)}; final after speech end: median {st.median(after_end):.2f}s max {max(after_end):.2f}s; "
              f"first word -> final text: median {st.median(from_start):.1f}s max {max(from_start):.1f}s")
        print(f"     languages {langs}  flags {flags}  speakers {spk}  mean conf {st.mean(l['confidence'] for l in ls):.2f}")
print("devices:", json.dumps(M.get("devices")), "stats:", json.dumps(M.get("source_stats")))
