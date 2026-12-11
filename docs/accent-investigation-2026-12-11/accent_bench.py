"""One engine, several natural-speech sets: hypotheses + resource use (one process per engine for clean RAM numbers).
    python accent_bench.py <engine spec> <out.json> <set> [<set> ...]
spec: kili | indic:ta | whisper:<size>:<lang mode>  (lang mode: ref = manifest language, auto, en, ta)
Uses the application's own engine classes (backend/), unchanged. CPU only on this PC (no NVIDIA GPU)."""
import ctypes, ctypes.wintypes as W, json, sys, time
from pathlib import Path

PROJECT = Path(r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions")
sys.path.insert(0, str(PROJECT / "benchmarks"))
sys.path.insert(0, str(PROJECT / "backend"))
from bench_utils import load_wav, read_manifest  # noqa: E402


class PMC(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def mem_mb():
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.WorkingSetSize / 2**20), round(c.PeakWorkingSetSize / 2**20)


spec, out = sys.argv[1], Path(sys.argv[2])
sets = sys.argv[3:]
m0 = mem_mb()[0]
t0 = time.perf_counter()
if spec == "kili":
    import parakeet
    eng = parakeet.ParakeetONNX(PROJECT / "models" / "kili")
    run = lambda a, lang: eng.decode(eng.encode(a))
elif spec.startswith("indic:"):
    import indic
    eng = indic.IndicCTC(PROJECT / "models" / "indic", spec.split(":")[1])
    run = lambda a, lang: eng.decode(eng.encode(a))
else:
    from whisper_onnx import WhisperONNX
    _, size, mode = spec.split(":")
    eng = WhisperONNX(PROJECT / "models" / f"whisper-{size}")

    def run(a, lang):
        l = {"ref": lang if lang in ("en", "ta") else None, "auto": None}.get(mode, mode)
        return eng.decode(eng.encode(a), language=l)
load_s = time.perf_counter() - t0
m1 = mem_mb()[0]
import numpy as np
run(np.zeros(16000, np.float32), "en")                     # warm-up
res = {"spec": spec, "load_s": round(load_s, 2), "ram_before_mb": m0, "ram_loaded_mb": m1, "sets": {}}
for s in sets:
    items = read_manifest(PROJECT / "benchmarks" / "data" / s / "manifest.jsonl")
    clips, wall, cpu, audio = [], 0.0, 0.0, 0.0
    for it in items:
        a = load_wav(it["audio_path"])
        w0, c0 = time.perf_counter(), time.process_time()
        r = run(a, it.get("language"))
        dw, dc = time.perf_counter() - w0, time.process_time() - c0
        wall += dw; cpu += dc; audio += len(a) / 16000
        clips.append({"audio": it["audio"], "reference": it["reference"], "language": it.get("language"),
                      "segments": it.get("segments"), "hypothesis": r.get("text", ""), "hyp_language": r.get("language"),
                      "avg_logprob": r.get("avg_logprob"), "words": r.get("words"), "seconds": round(dw, 3),
                      "cpu_seconds": round(dc, 3), "audio_seconds": round(len(a) / 16000, 2)})
    res["sets"][s] = {"clips": clips, "audio_s": round(audio, 1), "wall_s": round(wall, 1), "cpu_s": round(cpu, 1),
                      "RTF": round(wall / audio, 3), "cpu_cores_busy": round(cpu / wall, 1)}
    print(spec, s, res["sets"][s]["RTF"], flush=True)
res["ram_peak_mb"] = mem_mb()[1]
out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
