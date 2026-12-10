"""P2 compare microphones, P4 audio-check report (devices, dropouts, recognised text), P5 processed audio."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import SR, FakeEngine, make_session, tone_speech
import diagnostics as D


def has_mic():
    try:
        import soundcard as sc
        return bool(sc.all_microphones())
    except Exception:
        return False


class Isolation(unittest.TestCase):
    def test_best_mic_hears_you_and_not_the_room(self):
        me = {"webcam": {"speech_level_dbfs": -40.0}, "headset": {"speech_level_dbfs": -25.0}}
        nearby = {"webcam": {"speech_level_dbfs": -42.0}, "headset": {"speech_level_dbfs": -55.0}}
        iso, best = D.isolation(me, nearby)
        self.assertEqual(iso, {"webcam": 2.0, "headset": 30.0})
        self.assertEqual(best, "headset")

    def test_mic_that_never_hears_the_room_wins(self):
        me = {"a": {"speech_level_dbfs": -30.0}, "b": {"speech_level_dbfs": -20.0}}
        nearby = {"a": {"speech_level_dbfs": None}, "b": {"speech_level_dbfs": -45.0}}
        iso, best = D.isolation(me, nearby)
        self.assertIsNone(iso["a"])
        self.assertEqual(best, "a")

    def test_silent_device_is_reported_and_never_recommended(self):
        m = D.source_metrics(np.zeros(SR * 2, np.float32))
        self.assertIn("no signal", m["no_signal"])
        me = {"dead": {"no_signal": "x", "speech_level_dbfs": None}, "ok": {"speech_level_dbfs": -30.0}}
        nearby = {"dead": {"no_signal": "x"}, "ok": {"speech_level_dbfs": -50.0}}
        iso, best = D.isolation(me, nearby)
        self.assertEqual(best, "ok")
        self.assertNotIn("dead", iso)

    def test_metrics(self):
        x = tone_speech(2.0, level=0.05)
        m = D.source_metrics(x)
        self.assertEqual(m["seconds"], 2.0)
        self.assertEqual(m["clipping_pct"], 0.0)


@unittest.skipUnless(has_mic(), "no microphone")
class RealDevices(unittest.TestCase):
    def test_check_reports_devices_and_recognised_text(self):
        with tempfile.TemporaryDirectory() as d:
            m = D.run_check("mic", 3, d, None, {}, transcribe=lambda x, src: "hello")
        self.assertIn("mic", m["devices"])
        self.assertTrue(m["devices"]["mic"]["name"])
        self.assertIn("dropouts", m["devices"]["mic"])

    def test_compare_records_every_mic_at_once(self):
        import soundcard as sc
        res, errors = D.compare_mics(3, None, transcribe=None)
        self.assertEqual(set(res), {m.name for m in sc.all_microphones()} - {e.split(':')[0] for e in errors})
        self.assertTrue(any(v["windows_default"] for v in res.values()))


class ProcessedAudio(unittest.TestCase):
    def test_model_input_saved_with_index(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        with tempfile.TemporaryDirectory() as d:
            w = D.WavWriter(Path(d) / "p.wav")
            s._proc = {"system": {"writer": w, "pos": 0.0, "index": []}}
            s.process_utterance("system", tone_speech(2.0, level=0.01), 5.0, 7.0)
            s.process_utterance("system", tone_speech(1.0, level=0.3), 20.0, 21.0)
            w.close()
            from bench_utils import load_wav
            y = load_wav(Path(d) / "p.wav")
            idx = s._proc["system"]["index"]
        self.assertEqual([e["meeting_t_start"] for e in idx], [5.0, 20.0])
        self.assertAlmostEqual(idx[1]["offset_s"], 2.3, places=2)
        self.assertAlmostEqual(len(y) / SR, 2.0 + 0.3 + 1.0 + 0.3, delta=0.01)
        a, b = y[: 2 * SR], y[int(2.3 * SR): int(3.3 * SR)]
        r = lambda x: float(np.sqrt(np.mean(x ** 2)))
        self.assertAlmostEqual(r(a) / r(b), 1.0, delta=0.15)       # saved AFTER levelling: same loudness


if __name__ == "__main__":
    unittest.main()
