import sys
from pathlib import Path
P=Path(r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions")
sys.path.insert(0,str(P/"benchmarks"));sys.path.insert(0,str(P/"backend"))
from bench_utils import load_wav, read_manifest
import parakeet
m=parakeet.ParakeetONNX(P/"models"/"kili")
items=read_manifest(P/"benchmarks"/"data"/"edacc_indian"/"manifest.jsonl")
for w in ["kadai","specials","lasagna","kinds"]:
    for it in items:
        if w in it["reference"].lower():
            f,n=m.encode(load_wav(it["audio_path"]))
            m.set_hotwords([w]); raw=m._greedy(f,n)
            for bonus in (1.5,3.0,5.0):
                m.set_hotwords([w],token_bonus=bonus); b=m._greedy(f,n,m._graph)
                print(w,bonus,"changed" if b["ids"]!=raw["ids"] else "same",round(b["score"]-raw["score"],2),"|",m._text(b["ids"])[:120])
            break
