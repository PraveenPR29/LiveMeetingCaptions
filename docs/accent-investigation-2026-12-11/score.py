import json, re, sys
from pathlib import Path
P=Path(r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions")
sys.path.insert(0,str(P/"benchmarks"))
from bench_utils import error_counts, rates, normalize
TA=re.compile(r"[\u0B80-\u0BFF]"); LAT=re.compile(r"[A-Za-z]")
def tot(pairs,lang):
    t={}
    for r,h in pairs:
        for k,v in error_counts(r,h,lang).items(): t[k]=t.get(k,0)+v
    return rates(t)
def split(h):
    w=h.split(); return " ".join(x for x in w if TA.search(x))," ".join(x for x in w if LAT.search(x) and not TA.search(x))
E={n:json.load(open(f,encoding="utf-8")) for n,f in [("kili","kili.json"),("indic_ta","indic_ta.json"),("whisper_small","wsmall_ref.json"),("whisper_turbo","wturbo_ref.json"),("turbo_auto","wturbo_auto.json"),("turbo_forced_ta","wturbo_ta.json")]}
for n,d in E.items():
    print(f"\n== {n}  load {d['load_s']}s  ram_peak {d.get('ram_peak_mb')}")
    for s,v in d["sets"].items():
        c=v["clips"]; line=f"  {s:13s} RTF {v['RTF']:.3f} cpu_s {v['cpu_s']} wall_s {v['wall_s']} cores {round(v['cpu_s']/max(v['wall_s'],1e-9),1)}"
        if s=="edacc_indian":
            wer,cer=tot([(x["reference"],x["hypothesis"]) for x in c],"en")[:2]
            tam=sum(len([w for w in x["hypothesis"].split() if TA.search(w)]) for x in c)
            line+=f" | WER {wer:.1%} CER {cer:.1%} tamil-script words {tam}"
        elif s=="mile_tamil":
            wer,cer=tot([(x["reference"],x["hypothesis"]) for x in c],"ta")[:2]
            lat=sum(len([w for w in x["hypothesis"].split() if LAT.search(w)]) for x in c)
            line+=f" | WER {wer:.1%} CER {cer:.1%} latin words {lat}"
        else:
            ta=[];en=[];rec=0;nen=0;en_in_ta=0
            for x in c:
                seg={g["language"]:g["reference"] for g in x["segments"]}
                ht,he=split(x["hypothesis"]); ta.append((seg["ta"],ht)); en.append((seg["en"],he))
                rw=normalize(seg["en"]).split(); hw=set(normalize(he).split()); nen+=len(rw); rec+=sum(w in hw for w in rw)
            line+=f" | Tamil-part CER {tot(ta,'ta')[1]:.1%} WER {tot(ta,'ta')[0]:.1%} | English-part WER {tot(en,'en')[0]:.1%} recall {rec/nen:.1%}"
        print(line)
# routing simulations on edacc: Kili, fallback to turbo when low confidence / Tamil script
k=E["kili"]["sets"]["edacc_indian"]["clips"]; w=E["whisper_turbo"]["sets"]["edacc_indian"]["clips"]
print("\n== EdAcc per-clip oracle/fallback")
best=[]
for a,b in zip(k,w):
    ea=sum(error_counts(a["reference"],a["hypothesis"],"en").get(x,0) for x in ("sub","del","ins","S","D","I"))
    best.append((a,b))
def sim(rule):
    pairs=[(a["reference"], b["hypothesis"] if rule(a) else a["hypothesis"]) for a,b in zip(k,w)]
    return tot(pairs,"en")[0], sum(bool(rule(a)) for a in k)
print(" keys", error_counts(k[0]["reference"],k[0]["hypothesis"],"en"))
import itertools
orc=[]
for a,b in zip(k,w):
    ca=error_counts(a["reference"],a["hypothesis"],"en"); cb=error_counts(b["reference"],b["hypothesis"],"en")
    ka=[x for x in ca if x not in("n","N","ref_words","words","chars","ref_chars","n_words","n_chars")]
    orc.append(a["hypothesis"] if sum(ca[x] for x in ka if "char" not in x)<=sum(cb[x] for x in ka if "char" not in x) else b["hypothesis"])
print(" oracle best-of-2 WER", f"{tot([(a['reference'],h) for a,h in zip(k,orc)],'en')[0]:.1%}")
for tau in (0.5,0.7,0.8,0.9):
    r=lambda a: bool(TA.search(a["hypothesis"]) or (a["words"] and min(x[3] for x in a["words"])<tau))
    wer,n=sim(r); print(f" fallback if Tamil-script or min word conf<{tau}: WER {wer:.1%} clips sent {n}/30")
wer,n=sim(lambda a: bool(TA.search(a["hypothesis"]))); print(f" fallback only if Tamil-script in English clip: WER {wer:.1%} clips {n}/30")
print("\n== Kili Tamil-script words on EdAcc:")
for a in k:
    t=[x for x in a["hypothesis"].split() if TA.search(x)]
    if t: print("  ",t,"| ref:",a["reference"][:90])
print("\n== switch examples (kili / turbo / indic)")
for i in (0,3,7):
    for n in ("kili","whisper_turbo","turbo_auto","indic_ta"):
        print(f"  {n:14s}", E[n]["sets"]["switch_ta_en"]["clips"][i]["hypothesis"][:150])
    print("  REF           ", E["kili"]["sets"]["switch_ta_en"]["clips"][i]["reference"][:150])
