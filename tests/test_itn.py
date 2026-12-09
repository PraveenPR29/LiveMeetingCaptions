"""Spoken numbers -> digits for captions (itn.py): converts what is clearly a number, leaves ordinary words."""
import unittest

import helpers  # noqa: F401
from itn import numbers_to_digits as f


class Numbers(unittest.TestCase):
    def test_converted(self):
        self.assertEqual(f("north of forty billion."), "north of 40 billion.")
        self.assertEqual(f("up four point five percent to two thousand three hundred lots"),
                         "up 4.5% to 2300 lots")
        self.assertEqual(f("In twenty twenty one we grew twelve percent."), "In 2021 we grew 12%.")
        self.assertEqual(f("We raised seventeen billion dollars"), "We raised $17 billion")
        self.assertEqual(f("It costs three hundred and fifty dollars."), "It costs $350.")
        self.assertEqual(f("stop loss at fifty pips and five lots"), "stop loss at 50 pips and 5 lots")
        self.assertEqual(f("about twenty five thousand clients"), "about 25,000 clients")

    def test_left_alone(self):
        for s in ("One of them said the two teams will meet.", "I have one question, maybe two.",
                  "restarted at nine thirty", "Five, six, seven of them.", "The MT5 server is up.",
                  "வணக்கம் எல்லாருக்கும்"):
            self.assertEqual(f(s), s)

    def test_tamil_untouched_numbers_converted(self):
        self.assertEqual(f("சம்பளம் twenty five thousand வந்துருச்சு."), "சம்பளம் 25,000 வந்துருச்சு.")


if __name__ == "__main__":
    unittest.main()
