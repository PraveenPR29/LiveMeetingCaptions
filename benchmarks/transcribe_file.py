"""Run THIS app's full caption pipeline (segmentation, sentence lines, language routing, second pass) on a
recording, as if it were live meeting audio, and save the transcript in the app's own JSON format.

    python benchmarks/transcribe_file.py recording.wav out.json [--language auto] [--languages en,ta]
        [--custom-words "MT5, Redis"] [--topic "forex trading platform release"]

The audio is processed block by block with a simulated clock; each line records when it would have been shown
(shown_at = end of speech + measured processing time), so caption latency is measured, not assumed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import SR, load_wav  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--languages", default=None)
    ap.add_argument("--custom-words", default=None)
    ap.add_argument("--topic", default=None)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()

    import config
    import audio_capture
    import session as S
    settings = dict(config.DEFAULTS)
    settings.update({"language": a.language, "speaker_names": False, "source": "system"})
    if a.languages:
        settings["languages"] = a.languages
    if a.custom_words is not None:
        settings["custom_words"] = a.custom_words
    if a.topic is not None:
        settings["meeting_topic"] = a.topic
    if a.no_verify:
        settings["verify"] = False
    s = S.Session(lambda m: None, lambda: settings)
    s.load_model()
    s._prepare_engine(a.language)
    s._eng_ready.wait()
    s.meeting = {"id": Path(a.wav).stem, "title": Path(a.wav).name, "lines": [], "speakers": {}, "settings": settings}
    s.running = True
    sim = {"t": 0.0}
    s.clock = lambda: sim["t"]
    if hasattr(s, "verify_sync"):
        s.verify_sync = True                      # file mode: second pass runs inline (still timed)

    def on_utt(source, audio, t0, t1, speech_s):
        w0 = time.perf_counter()
        before = {id(l) for l in s.meeting["lines"]}
        s.process_utterance(source, audio, t0, t1, speech_s)
        dt = time.perf_counter() - w0
        for l in s.meeting["lines"]:
            if id(l) not in before:
                l["shown_at"] = round(sim["t"] + dt, 2)
            elif l.get("updated_at") is not None and l["updated_at"] == sim["t"]:
                l["updated_at"] = round(sim["t"] + dt, 2)

    x = load_wav(a.wav)
    st = audio_capture.SourceStream("system", on_utt, lambda: sim["t"], s.vad.stream())
    blk = audio_capture.BLOCK
    for i in range(0, len(x) - blk + 1, blk):
        sim["t"] = (i + blk) / SR
        st._process(x[i:i + blk].astype(np.float32))
    st._flush()
    s.flush_turns()
    if hasattr(s, "drain_verification"):
        s.drain_verification()
    Path(a.out).write_text(json.dumps(s.meeting, ensure_ascii=False, indent=1), encoding="utf-8")
    lat = [l["shown_at"] - l["t_end"] for l in s.meeting["lines"] if "shown_at" in l]
    print(f"{len(s.meeting['lines'])} lines; caption latency after end of speech: mean {np.mean(lat):.2f}s, "
          f"p95 {np.percentile(lat, 95):.2f}s" if lat else "no lines")


if __name__ == "__main__":
    main()
