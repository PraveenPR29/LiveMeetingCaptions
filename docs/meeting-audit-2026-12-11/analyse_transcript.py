"""Text-only analysis of the 11 Dec 17:06 meeting export (no audio available).
'You' = microphone source (session._who: every mic line without a voice profile is 'You');
'Speaker N' = meeting (system) audio with speaker tracking."""
import re, sys, difflib, collections

path = sys.argv[1]
L = []
for s in open(path, encoding="utf-8"):
    m = re.match(r"\[(\d\d):(\d\d):(\d\d)\] ([^:]+): (.*)", s.strip())
    if m:
        h, mi, se, who, text = m.groups()
        L.append({"i": len(L), "t": int(h) * 3600 + int(mi) * 60 + int(se), "who": who, "text": text,
                  "src": "mic" if who == "You" else "system"})

TA = re.compile(r"[஀-௿]")
LA = re.compile(r"[A-Za-z]")
FILL = {"ம்", "உம்", "ஹம்", "ஆ", "yeah", "ok", "okay", "hmm", "yes", "no", "what", "cool", "whoa", "please",
        "video", "two", "நீ", "முக்"}
def words(t): return re.findall(r"[\w஀-௿']+", t.lower())
def filler_only(t):
    w = words(t)
    return len(w) <= 2 and all(x in FILL for x in w) or len(w) <= 1

def ts(t): return f"{t//3600:02d}:{t%3600//60:02d}:{t%60:02d}"

print("lines", len(L), " duration ~", ts(L[-1]["t"]))
print("by label", dict(collections.Counter(l["who"] for l in L)))
fill = [l for l in L if filler_only(l["text"])]
print("one-word / filler-only lines", len(fill), f"({len(fill)/len(L):.0%})", dict(collections.Counter(l["who"] for l in fill)))

inv = [(L[k-1], L[k]) for k in range(1, len(L)) if L[k]["t"] < L[k-1]["t"]]
print("timestamp order inversions", len(inv), [ts(b["t"]) for a, b in inv])

gaps = [(L[k-1]["t"], L[k]["t"]) for k in range(1, len(L)) if L[k]["t"] - L[k-1]["t"] >= 60]
print("gaps >= 60 s between consecutive captions:", [(ts(a), ts(b), b - a) for a, b in gaps])
last_sys_content = max(l["t"] for l in L if l["src"] == "system" and not filler_only(l["text"]))
print("last non-filler meeting-audio line", ts(last_sys_content))
after = [l for l in L if l["t"] > last_sys_content]
print(f"after it: {len(after)} lines, all labels {dict(collections.Counter(l['who'] for l in after))}, "
      f"filler-only {sum(filler_only(l['text']) for l in after)}")

def script(t):
    a, b = len(TA.findall(t)), len(LA.findall(t))
    return "mixed" if a and b else "tamil" if a else "latin" if b else "none"
print("script per line", dict(collections.Counter(script(l["text"]) for l in L)))
print("non-filler lines by script and label")
for who in ("You", "Speaker 2", "Speaker 3"):
    print(" ", who, dict(collections.Counter(script(l["text"]) for l in L if l["who"] == who and not filler_only(l["text"]))))

# ---- duplicates: same speech captioned from both sources
def contain(a, b):
    """share of the shorter line's words found (in order) in the longer one"""
    wa, wb = words(a), words(b)
    if len(wa) > len(wb): wa, wb = wb, wa
    if not wa: return 0.0
    sm = difflib.SequenceMatcher(None, wa, wb)
    return sum(m.size for m in sm.get_matching_blocks()) / len(wa)

pairs = []
for a in L:
    if a["src"] != "mic": continue
    for b in L:
        if b["src"] == "system" and abs(a["t"] - b["t"]) <= 10 and len(words(a["text"])) >= 2 and contain(a["text"], b["text"]) >= 0.6:
            pairs.append((a, b))
print(f"\nlikely duplicate pairs (mic line >=2 words, >=60% of the shorter line's words in the other, <=10 s): {len(pairs)}")

def app_is_echo(mic, strict=True):
    """session._is_echo, applied with the lines that existed when the mic line was added (list order)"""
    before = L[:mic["i"]]
    recent = [l["text"].lower() for l in before[-8:] if l["src"] == "system" and abs(l["t"] - mic["t"]) < 15]
    need = 0.6 if strict else 0.45
    return any(difflib.SequenceMatcher(None, mic["text"].lower(), r).ratio() > need for r in recent)

for a, b in pairs:
    first = "mic first" if a["i"] < b["i"] else "system first"
    r = difflib.SequenceMatcher(None, a["text"].lower(), b["text"].lower()).ratio()
    print(f"  [{ts(a['t'])}] You: {a['text']!r}\n  [{ts(b['t'])}] {b['who']}: {b['text']!r}\n"
          f"     {first}; char ratio {r:.2f}; word containment {contain(a['text'], b['text']):.2f}; "
          f"app text check would drop: strict {app_is_echo(a)}, loose {app_is_echo(a, False)}")
mic_content = [l for l in L if l["src"] == "mic" and not filler_only(l["text"]) and l["t"] <= last_sys_content]
print(f"mic content lines during the call part (<= {ts(last_sys_content)}): {len(mic_content)}; "
      f"of these duplicates: {len({id(a) for a, _ in pairs})}")
