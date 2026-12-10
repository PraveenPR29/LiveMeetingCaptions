"""Audio segmentation (audio_capture.SourceStream) with a deterministic fake VAD and synthetic signals,
plus the real Silero VAD on real speech where the benchmark data is available."""
import unittest

import numpy as np

from helpers import DATA, SR, EnergyFakeVAD, feed, silence, tone_speech
import audio_capture as ac


def collect(vad=None):
    out = []
    st = ac.SourceStream("system", lambda *a: out.append(a), lambda: 0.0, vad if vad is not None else EnergyFakeVAD())
    return st, out


class Segmentation(unittest.TestCase):
    def test_short_pause_keeps_one_utterance(self):
        st, out = collect()
        feed(st, np.concatenate([silence(0.5), tone_speech(1.5), silence(0.3), tone_speech(1.5), silence(1.0)]))
        self.assertEqual(len(out), 1, "a 0.3 s pause must not split the utterance")

    def test_long_pause_splits(self):
        st, out = collect()
        feed(st, np.concatenate([silence(0.5), tone_speech(1.5), silence(1.0), tone_speech(1.5), silence(1.0)]))
        self.assertEqual(len(out), 2)

    def test_times_and_tail(self):
        st, out = collect()
        feed(st, np.concatenate([silence(1.0), tone_speech(2.0), silence(1.5)]))
        source, audio, t0, t1, speech_s = out[0]
        self.assertAlmostEqual(t0, 1.0 - ac.PRE_ROLL_BLOCKS * ac.BLOCK / SR, delta=0.07)   # pre-roll included
        self.assertAlmostEqual(t1 - t0, len(audio) / SR, places=3)
        self.assertLess(len(audio) / SR, 2.0 + 0.32 + ac.KEEP_TAIL_S + 0.1)   # trailing silence trimmed
        self.assertAlmostEqual(speech_s, 2.0, delta=0.1)

    def test_short_word_is_kept(self):
        """v1.0 dropped utterances under 0.5 s total: short replies like 'Yes.' disappeared."""
        st, out = collect()
        feed(st, np.concatenate([silence(0.5), tone_speech(0.35), silence(1.0)]))
        self.assertEqual(len(out), 1)

    def test_click_is_dropped(self):
        st, out = collect()
        feed(st, np.concatenate([silence(0.5), tone_speech(0.064), silence(1.0)]))
        self.assertEqual(out, [])

    def test_long_monologue_is_cut(self):
        st, out = collect()
        feed(st, np.concatenate([tone_speech(40.0), silence(1.0)]))
        self.assertGreaterEqual(len(out), 2)
        self.assertTrue(all(len(a) / SR <= ac.HARD_MAX_S + 0.1 for _, a, *_ in out))

    def test_flush_emits_unfinished(self):
        st, out = collect()
        feed(st, np.concatenate([silence(0.3), tone_speech(1.0)]))
        self.assertEqual(out, [])
        st._flush()
        self.assertEqual(len(out), 1)

    def test_sources_are_independent(self):
        """Each source has its own VAD state and buffers: speech on one never ends up in the other."""
        mic, out_mic = collect()
        sysa, out_sys = collect()
        speech = np.concatenate([silence(0.3), tone_speech(1.0), silence(1.0)])
        quiet = silence(2.3, level=0.0005)
        clock = {"t": 0.0}
        for i in range(0, len(speech) - 512 + 1, 512):
            mic.clock = sysa.clock = lambda: clock["t"]
            mic._process(speech[i:i + 512])
            sysa._process(quiet[i:i + 512])
            clock["t"] += 512 / SR
        self.assertEqual(len(out_mic), 1)
        self.assertEqual(out_sys, [])

    def test_digital_silence_is_fed_to_vad_but_never_speech(self):
        """10 Dec tests: skipping digital silence left the VAD's memory at the last speech, and the start of the
        next sentence was missed. Silent blocks must reach the VAD (as silence) and never count as speech."""
        seen = []

        class Spy:
            def __call__(self, block):
                seen.append(float(np.abs(block).max()))
                return 0.99                                # even a VAD that says "speech" must not win here
        st, out = collect(Spy())
        feed(st, np.zeros(SR, np.float32))
        st._flush()
        self.assertEqual(len(seen), SR // 512, "every silent block reaches the VAD")
        self.assertEqual(max(seen), 0.0)
        self.assertEqual(out, [])
        # near-silent but not zero (soft passages of quiet speech): not fed, as before (benchmark regression)
        seen.clear()
        feed(st, silence(1.0, level=0.00003))
        self.assertEqual(seen, [])

    def test_energy_fallback_without_vad(self):
        st = ac.SourceStream("mic", lambda *a: None, lambda: 0.0, None)
        out = []
        st.on_utterance = lambda *a: out.append(a)
        feed(st, np.concatenate([silence(0.5), tone_speech(1.0, level=0.1), silence(1.0)]))
        self.assertEqual(len(out), 1)


@unittest.skipUnless((DATA / "ami_ihm" / "manifest.jsonl").exists(), "benchmark data not downloaded")
class RealVAD(unittest.TestCase):
    """Real Silero VAD on real meeting speech (public AMI clips)."""

    @classmethod
    def setUpClass(cls):
        from vad import SileroVAD
        from bench_utils import load_wav, read_manifest
        cls.vad = SileroVAD()
        cls.clip = load_wav(read_manifest(DATA / "ami_ihm" / "manifest.jsonl")[3]["audio_path"])

    def run_stream(self, audio):
        st, out = collect(self.vad.stream())
        feed(st, np.concatenate([silence(0.5), audio, silence(1.5)]))
        return out

    def test_normal_speech_detected(self):
        out = self.run_stream(self.clip)
        self.assertGreaterEqual(len(out), 1)
        self.assertGreater(sum(o[4] for o in out), 0.5 * len(self.clip) / SR)

    def test_quiet_speech_detected(self):
        """v1.0's fixed energy threshold missed speech at this level; the VAD with input gain must find it."""
        out = self.run_stream(self.clip * 0.05)
        self.assertGreaterEqual(len(out), 1)
        self.assertGreater(sum(o[4] for o in out), 0.4 * len(self.clip) / SR)

    def test_noise_not_detected(self):
        rng = np.random.default_rng(0)
        out = self.run_stream((rng.standard_normal(SR * 5) * 0.01).astype(np.float32))
        self.assertEqual(out, [])

    def test_speech_after_digital_silence_found(self):
        """Speech, 3 s of digital silence, speech again: both are found, and the second starts on time."""
        x = self.clip[: SR * 3]
        out = self.run_stream(np.concatenate([x, np.zeros(SR * 3, np.float32), x]))
        self.assertGreaterEqual(len(out), 2)
        second_start = 0.5 + 6.0                              # run_stream adds 0.5 s before
        self.assertTrue(any(abs(o[2] - second_start) < 0.6 for o in out), [round(o[2], 2) for o in out])

    def test_stream_matches_batch(self):
        s = self.vad.stream()
        x = self.clip[: 512 * 60]
        streamed = np.array([s(x[i:i + 512]) for i in range(0, len(x), 512)])
        batch = self.vad.probs(x)
        self.assertLess(float(np.abs(streamed - batch).max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
