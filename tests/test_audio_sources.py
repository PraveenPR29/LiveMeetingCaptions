"""Source intelligence: echo / duplicate remote speech, own-voice gating (nearby people), overlap flags,
diagnostics metrics. Real speech from the public benchmark data where available, otherwise synthetic signals."""
import unittest

import numpy as np

from helpers import DATA, SR, FakeEngine, make_session, tone_speech
import diagnostics as D


def room_echo(x, delay_s=0.04, gain=0.4, seed=0):
    rng = np.random.default_rng(seed)
    n = int(0.3 * SR)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail *= np.sqrt(10 ** (-0.5) / (tail ** 2).sum())
    tail[0] += 1.0
    y = np.convolve(np.tanh(2.5 * x) / 2.5, tail)[: len(x)]
    return gain * np.concatenate([np.zeros(int(delay_s * SR)), y])[: len(x)].astype(np.float32)


def speech_pair():
    from bench_utils import load_wav, read_manifest
    items = read_manifest(DATA / "ami_ihm" / "manifest.jsonl")
    a = np.concatenate([load_wav(items[i]["audio_path"]) for i in (0, 1)])[: 6 * SR]
    b = np.concatenate([load_wav(items[i]["audio_path"]) for i in (5, 6)])[: 6 * SR]
    return a, b


HAS_DATA = (DATA / "ami_ihm" / "manifest.jsonl").exists()


@unittest.skipUnless(HAS_DATA, "benchmark data not downloaded")
class Echo(unittest.TestCase):
    def test_echo_scores(self):
        remote, me = speech_pair()
        self.assertGreaterEqual(D.echo_score(room_echo(remote), remote)[0], D.ECHO_DROP)        # duplicate
        self.assertLess(D.echo_score(me, remote)[0], D.ECHO_THRESHOLD)                          # unrelated
        s, lag = D.echo_score(room_echo(remote, delay_s=0.08), remote)
        self.assertAlmostEqual(lag, 0.08, delta=0.035)                                           # acoustic delay

    def test_session_drops_duplicate_but_keeps_own_words(self):
        remote, me = speech_pair()
        eng = FakeEngine("kili", text="we will release on friday")
        s, st, ev = make_session(engines={"kili": eng})

        class Stream:
            def audio_between(self, t0, t1):
                return remote
        s.capture = type("C", (), {"stream": lambda self, src: Stream() if src == "system" else None})()
        s.process_utterance("mic", room_echo(remote), 0.0, 6.0)          # only the loudspeaker: dropped
        self.assertEqual(s.meeting["lines"], [])
        self.assertEqual(s.meeting["source_stats"]["echo_dropped"], 1)
        eng.text = "okay I will check the deposit page"
        s.process_utterance("mic", me, 10.0, 16.0)                        # the user: kept
        self.assertEqual(len(s.meeting["lines"]), 1)


class VoiceGate(unittest.TestCase):
    def gated_session(self, sims, setting="label"):
        s, st, ev = make_session({"nearby_voices": setting}, engines={"kili": FakeEngine("kili")})
        me = np.zeros(4, np.float32); me[0] = 1.0
        s.profiles = type("P", (), {"my_voice": lambda self: me})()
        it = iter(sims)

        def embed(audio):
            v = next(it)
            return np.array([v, np.sqrt(max(0.0, 1 - v * v)), 0, 0], np.float32)
        s.speaker_enc = type("E", (), {"embed": staticmethod(embed)})()
        return s, ev

    def test_user_nearby_and_uncertain(self):
        s, ev = self.gated_session([0.7, 0.05, 0.27])
        s.process_utterance("mic", tone_speech(2.0), 0.0, 2.0)
        s.process_utterance("mic", tone_speech(2.0), 2.5, 4.5)            # nearby person right after: own line
        s.process_utterance("mic", tone_speech(2.0), 10.0, 12.0)
        L = s.meeting["lines"]
        self.assertEqual([l["who"] for l in L], ["You", "Nearby voice", "You"])
        self.assertTrue(L[1]["nearby"])
        self.assertTrue(L[2]["overlap"])                                  # uncertain: other voices at the same time

    def test_hide_nearby(self):
        s, ev = self.gated_session([0.05], setting="hide")
        s.process_utterance("mic", tone_speech(2.0), 0.0, 2.0)
        self.assertEqual(s.meeting["lines"], [])
        self.assertEqual(s.meeting["source_stats"]["nearby"], 1)

    def test_no_enrolment_means_no_gating(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        s.profiles = type("P", (), {"my_voice": lambda self: None})()
        s.process_utterance("mic", tone_speech(2.0), 0.0, 2.0)
        # without an enrolled voice nobody is identified: the line says where it came from, not "You"
        # (transcript quality Phase 1, docs/MEETING_QUALITY_AUDIT_2026-12-11.md)
        self.assertEqual(s.meeting["lines"][0]["who"], "Microphone")
        self.assertEqual(s.meeting["lines"][0]["speaker"], "mic")
        self.assertNotIn("nearby", s.meeting["lines"][0])


class Enhancement(unittest.TestCase):
    def test_gtcrn_keeps_length_and_reduces_noise(self):
        import enhance
        if not enhance.MODEL.exists():
            self.skipTest("gtcrn model not present")
        g = enhance.GTCRN()
        rng = np.random.default_rng(0)
        x = tone_speech(2.0, level=0.1) + (rng.standard_normal(2 * SR) * 0.03).astype(np.float32)
        y = g(x)
        self.assertEqual(len(y), len(x))
        self.assertTrue(np.isfinite(y).all())
        quiet = (rng.standard_normal(SR) * 0.03).astype(np.float32)
        self.assertLess(float(np.sqrt(np.mean(g(quiet) ** 2))), 0.03)      # pure noise is attenuated


class Diagnostics(unittest.TestCase):
    def test_metrics_and_advice(self):
        quiet = (np.random.default_rng(0).standard_normal(SR * 4) * 0.0005).astype(np.float32)
        clipped = np.clip(tone_speech(4.0, level=0.9), -1, 1)
        m = D.analyze(mic=clipped, system=quiet)
        self.assertGreater(m["mic"]["clipping_pct"], 0.05)
        self.assertTrue(any("clipping" in a for a in m["advice"]))

    def test_wav_writer_round_trip(self):
        import tempfile
        from pathlib import Path
        from bench_utils import load_wav
        x = tone_speech(1.0, level=0.1)
        with tempfile.TemporaryDirectory() as d:
            w = D.WavWriter(Path(d) / "a.wav")
            w.write(x[:8000]); w.write(x[8000:]); w.close()
            self.assertLess(float(np.abs(load_wav(Path(d) / "a.wav") - x).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
