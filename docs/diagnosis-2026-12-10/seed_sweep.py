"""One stream_sim run with a different stream order (seed). usage: seed_sweep.py <backend> <set> <quiet> <seed>"""
import functools, json, sys
sys.path.insert(0, r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions\benchmarks")
import stream_sim
backend, set_name, quiet, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
stream_sim.build_stream = functools.partial(stream_sim.build_stream, seed=seed)
from pathlib import Path
r = stream_sim.run(Path(backend), set_name, 25 if set_name != "switch_ta_en" else 15, quiet, "auto")
print(json.dumps({"set": set_name, "seed": seed, "quiet": quiet, "wer": r["stream_WER"], "del": r["del"]}))
