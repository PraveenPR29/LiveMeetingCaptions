"""Scoring and audio helpers of the benchmark framework."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import helpers  # noqa: F401  (paths)
from bench_utils import align, error_counts, load_wav, normalize, rates, resample, save_wav


class Scoring(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(normalize("Um, we'll ship the API — next week!"), "we'll ship the api next week")
        self.assertEqual(normalize("SO THEY'VE GOT IT"), "so they've got it")

    def test_alignment_counts(self):
        self.assertEqual(align("a b c d".split(), "a x c d e".split()), (1, 0, 1))   # 1 sub, 1 ins
        self.assertEqual(align("a b c d".split(), "a c d".split()), (0, 1, 0))       # 1 del

    def test_wer_cer(self):
        c = error_counts("the cat sat", "the bat sat")
        w, ch = rates(c)
        self.assertAlmostEqual(w, 1 / 3)
        self.assertAlmostEqual(ch, 1 / 9)

    def test_tamil_cer(self):
        c = error_counts("வணக்கம் நண்பா", "வணக்கம் நண்பா", "ta")
        self.assertEqual(rates(c), (0.0, 0.0))


class Audio(unittest.TestCase):
    def test_resample_keeps_tone(self):
        t = np.arange(48000) / 48000
        y = resample(np.sin(2 * np.pi * 440 * t).astype(np.float32), 48000)
        self.assertEqual(len(y), 16000)
        f = np.argmax(np.abs(np.fft.rfft(y))) * 16000 / len(y)
        self.assertAlmostEqual(f, 440, delta=2)

    def test_pcm_and_float_wav(self):
        x = (0.5 * np.sin(np.arange(16000) / 10)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"
            save_wav(p, x)
            self.assertLess(float(np.abs(load_wav(p) - x).max()), 1e-3)
            q = Path(d) / "f.wav"          # IEEE float WAV (AMI stores audio like this)
            data = x.astype("<f4").tobytes()
            hdr = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE" + b"fmt " + struct.pack(
                "<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32) + b"data" + struct.pack("<I", len(data))
            q.write_bytes(hdr + data)
            self.assertLess(float(np.abs(load_wav(q) - x).max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
