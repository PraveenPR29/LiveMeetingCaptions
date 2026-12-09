"""Model front ends and decoders: reference checks without model files, real inference where files exist."""
import json
import unittest

import numpy as np

from helpers import DATA, MODELS, SR, tone_speech
import context_bias as cb
import indic
import whisper_onnx as W

HAS_KILI = (MODELS / "kili" / "onnx" / "encoder_int8.onnx.data").exists()
HAS_INDIC_HI = (MODELS / "indic" / "hi" / "model.int8.opt.onnx.data").exists()
HAS_WHISPER_SMALL = (MODELS / "whisper-small" / "onnx" / "encoder_model_quantized.onnx").exists()
HAS_DATA = (DATA / "synthetic_tech" / "manifest.jsonl").exists()


class IndicFrontEnd(unittest.TestCase):
    """Reference: AI4Bharat/NeMo AudioToMelSpectrogramPreprocessor (official TorchScript export)."""

    def test_filterbank_is_slaney_normalised(self):
        fb = indic.mel_filterbank(80, 512)
        self.assertEqual(fb.shape, (80, 257))
        # spot values of the reference filterbank (constants/4 of preprocessor.ts), rows/cols as [mel, bin]
        self.assertAlmostEqual(float(fb.max()), 0.026406555, places=6)
        # Slaney normalisation: every triangle has unit area in Hz (checked where triangles span many FFT bins)
        areas = fb.sum(axis=1) * (16000 / 512)
        self.assertLess(float(np.abs(areas[40:] - 1.0).max()), 0.05)

    @unittest.skipUnless(HAS_INDIC_HI, "Hindi model not downloaded")
    def test_frontend_reference_settings(self):
        m = indic.IndicCTC(MODELS / "indic", "hi")
        self.assertLess(float(np.abs(m.win[56:456] - np.hanning(400)).max()), 1e-6)   # symmetric Hann 400
        x = tone_speech(1.0)
        f, n = m.features(x)
        self.assertEqual(int(n[0]), len(x) // 160 + 1)                                  # n // hop + 1 frames
        self.assertEqual(f.shape[1], 80)

    def test_ctc_greedy_collapses_repeats_and_blanks(self):
        m = object.__new__(indic.IndicCTC)
        m.vocab, m.blank, m.lang = ["<unk>", "▁a", "b", "▁c", "<blk>"], 4, "hi"
        ids = [4, 1, 1, 4, 2, 2, 2, 4, 3, 4, 3]
        lp = np.full((len(ids), 5), -9.0, np.float32)
        lp[np.arange(len(ids)), ids] = -0.01
        self.assertEqual(m.decode(lp)["text"], "ab c c")


class WhisperParts(unittest.TestCase):
    def test_log_mel_shape_and_range(self):
        f = W.log_mel(tone_speech(2.0), W.mel_filters(128))
        self.assertEqual(f.shape, (1, 128, 3000))
        self.assertLessEqual(float(f.max() - f.min()), 2.0 + 1e-5)                 # max - 8 dB clamp, /4 scale

    def test_compression_ratio(self):
        self.assertLess(W.WhisperONNX._compression_ratio("we agreed to ship the payment api next week"), 2.4)
        self.assertGreater(W.WhisperONNX._compression_ratio("okay okay okay " * 20), 2.4)

    @unittest.skipUnless(HAS_WHISPER_SMALL and (DATA / "mucs_hindi" / "manifest.jsonl").exists(), "model/data")
    def test_language_detection_restricted(self):
        from bench_utils import load_wav, read_manifest
        m = W.WhisperONNX(MODELS / "whisper-small")
        x = load_wav(read_manifest(DATA / "mucs_hindi" / "manifest.jsonl")[0]["audio_path"])
        code, p = m.detect_language(m.encode(x), ["en", "ta", "hi"])
        self.assertEqual(code, "hi")
        self.assertGreater(p, 0.5)


class CustomWords(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(cb.parse_custom_words("MT5, MetaTrader; PostgreSQL\nRedis,,"),
                         ["MT5", "MetaTrader", "PostgreSQL", "Redis"])

    def test_spelling_only_changes_matching_words(self):
        words = ["MT5", "PostgreSQL", "Redis", "Withdrawal"]
        self.assertEqual(cb.apply_spelling("The MT five server and the mt-five bridge", words),
                         "The MT5 server and the MT5 bridge")
        self.assertEqual(cb.apply_spelling("use postgresql and REDIS", words), "use PostgreSQL and Redis")
        self.assertEqual(cb.apply_spelling("The withdrawal request", words), "The withdrawal request")
        self.assertEqual(cb.apply_spelling("red is my favourite colour", words), "red is my favourite colour")

    def test_context_graph_follows_partial_matches(self):
        g = cb.ContextGraph([[1, 2, 3], [2, 4]])
        s = g.step(0, 1)
        s = g.step(s, 2)                   # inside 1-2-3, and 2 also starts 2-4
        self.assertIn(3, g.bonus_tokens(s))
        self.assertIn(4, g.bonus_tokens(s))  # via the failure link
        self.assertTrue(g.end[g.step(s, 3)])

    @unittest.skipUnless(HAS_KILI, "Kili model not downloaded")
    def test_tokenizer_matches_vocab_scores(self):
        vocab = MODELS / "kili" / "tokenizer" / "tokenizer.vocab"
        if not vocab.exists():
            self.skipTest("tokenizer.vocab not downloaded")
        pieces = json.loads((MODELS / "kili" / "onnx" / "meta.json").read_text(encoding="utf-8"))["pieces"]
        a = cb.BPETokenizer.from_vocab_file(vocab)
        b = cb.BPETokenizer(pieces, [-i for i in range(len(pieces))])
        for w in ["PostgreSQL", "Kubernetes", "MT5", "சம்பளம்", "meeting"]:
            self.assertEqual(a.encode_word(w), b.encode_word(w))


@unittest.skipUnless(HAS_KILI and HAS_DATA, "Kili model or synthetic data not available")
class KiliInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import parakeet
        from bench_utils import load_wav, read_manifest
        cls.m = parakeet.ParakeetONNX(MODELS / "kili")
        cls.items = read_manifest(DATA / "synthetic_tech" / "manifest.jsonl")
        cls.load = staticmethod(load_wav)

    def item(self, text_start):
        return next(i for i in self.items if i["reference"].startswith(text_start))

    def test_confidence_is_genuine(self):
        r = self.m.transcribe(self.load(self.item("We deploy")["audio_path"]))
        self.assertLess(r["avg_logprob"], 0.0)                     # v1.0 returned a constant 0.0
        self.assertGreater(r["avg_logprob"], -1.0)
        self.assertTrue(r["words"] and r["words"][0][1] < r["words"][-1][1])

    def test_silence_gives_nothing(self):
        self.assertEqual(self.m.transcribe(np.zeros(SR * 2, np.float32))["text"], "")

    def test_custom_word_recovered_and_raw_kept(self):
        r = self.m.transcribe(self.load(self.item("Check the Redis")["audio_path"]), hotwords=["Redis", "PostgreSQL"])
        self.assertIn("Redis", r["text"])
        self.assertIn("raw_text", r)

    def test_custom_words_not_forced(self):
        for start in ("Red is my favourite", "We met a trader", "The python at the zoo"):
            r = self.m.transcribe(self.load(self.item(start)["audio_path"]),
                                  hotwords=["Redis", "MetaTrader", "Python", "PostgreSQL"])
            self.assertNotIn("Redis", r["text"])
            self.assertNotIn("MetaTrader", r["text"])
            self.assertFalse(r["boosted"], r["text"])

    def test_without_custom_words_output_equals_plain_greedy(self):
        a = self.load(self.item("We migrated")["audio_path"])
        f, n = self.m.encode(a)
        plain = self.m._greedy(f, n)["ids"]
        self.m.set_hotwords([])
        self.assertEqual(self.m._text(plain), self.m.decode((f, n))["text"])


if __name__ == "__main__":
    unittest.main()
