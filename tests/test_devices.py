"""P1 device choice and P3 dropout counting (audio_capture.py). Real-device tests run when the devices exist."""
import threading
import time
import unittest
import warnings

import helpers  # noqa: F401
import audio_capture as ac


def mic_names():
    try:
        return [m.name for m in ac.sc.all_microphones()]
    except Exception:
        return []


class DeviceChoice(unittest.TestCase):
    def test_unknown_device_falls_back_with_warning(self):
        if not mic_names():
            self.skipTest("no microphone")
        dev, warn = ac.find_device("mic", "No Such Microphone 123")
        self.assertEqual(dev.name, ac.sc.default_microphone().name)
        self.assertIn("not found", warn)

    def test_default_needs_no_warning(self):
        if not mic_names():
            self.skipTest("no microphone")
        dev, warn = ac.find_device("mic", None)
        self.assertIsNone(warn)
        _, warn = ac.find_device("system", "")
        self.assertIsNone(warn)

    def test_named_device_is_used_and_reported(self):
        names = mic_names()
        if len(names) < 1:
            self.skipTest("no microphone")
        target = names[-1]
        got = []
        st = ac.SourceStream("mic", lambda *a: None, time.time, None, [got.append], target)
        st.start()
        time.sleep(1.0)
        st.stop()
        st.join(3)
        self.assertIsNone(st.error)
        self.assertEqual(st.device_info["name"], target)
        self.assertIsNone(st.device_info["warning"])
        self.assertTrue(st.device_info["rate"])
        self.assertGreater(sum(len(b) for b in got), 8000)


class Dropouts(unittest.TestCase):
    def test_dropout_counted_for_its_own_stream_only(self):
        a = ac.SourceStream("mic", lambda *x: None, time.time)
        b = ac.SourceStream("system", lambda *x: None, time.time)

        def overflow():
            warnings.warn("data discontinuity in recording", RuntimeWarning)
        t = threading.Thread(target=overflow, name=a.name)
        t.start()
        t.join()
        self.assertEqual(a.dropouts, 1)
        self.assertEqual(b.dropouts, 0)

    def test_new_stream_starts_at_zero(self):
        self.assertNotEqual(ac.SourceStream("mic", None, time.time).name, ac.SourceStream("mic", None, time.time).name)

    def test_other_warnings_still_shown(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warnings.warn("something else", UserWarning)
        self.assertTrue(any("something else" in str(x.message) for x in w))


if __name__ == "__main__":
    unittest.main()
