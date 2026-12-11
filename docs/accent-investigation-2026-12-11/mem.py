import ctypes, ctypes.wintypes as W, sys
from pathlib import Path
P=Path(r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions"); sys.path.insert(0,str(P/"benchmarks")); sys.path.insert(0,str(P/"backend"))
from bench_utils import load_wav, read_manifest
class PMC(ctypes.Structure):
    _fields_=[("cb",W.DWORD),("PageFaultCount",W.DWORD)]+[(n,ctypes.c_size_t) for n in ("Peak","WS","a","b","c","d","PF","PPF")]
k=ctypes.WinDLL("kernel32"); k.K32GetProcessMemoryInfo.argtypes=[W.HANDLE,ctypes.c_void_p,W.DWORD]
def mem():
    c=PMC(); c.cb=ctypes.sizeof(PMC); k.K32GetProcessMemoryInfo(W.HANDLE(-1),ctypes.byref(c),c.cb); return round(c.WS/2**20),round(c.Peak/2**20)
spec=sys.argv[1]; base=mem()[0]
if spec=="kili":
    import parakeet; e=parakeet.ParakeetONNX(P/"models"/"kili"); run=lambda a:e.decode(e.encode(a))
elif spec=="indic":
    import indic; e=indic.IndicCTC(P/"models"/"indic","ta"); run=lambda a:e.decode(e.encode(a))
else:
    from whisper_onnx import WhisperONNX; e=WhisperONNX(P/"models"/f"whisper-{spec}"); run=lambda a:e.decode(e.encode(a),language="en")
loaded=mem()[0]
for it in read_manifest(P/"benchmarks"/"data"/"edacc_indian"/"manifest.jsonl")[:5]: run(load_wav(it["audio_path"]))
print(spec,"python base",base,"MB | after load",loaded,"MB | working set after 5 clips",mem()[0],"MB | peak",mem()[1],"MB")
