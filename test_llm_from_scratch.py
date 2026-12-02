import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import llm_from_scratch as m
class T(unittest.TestCase):
    def test_trained_text_scores_higher(self):
        model = m.BigramLM()
        model.train("ababababa")
        self.assertGreater(model.score("abab"), model.score("aaaa"))
    def test_sample_stays_in_vocab(self):
        model = m.BigramLM(); model.train("xyzxyz")
        text = model.sample("x", 6, seed=3)
        self.assertTrue(set(text) <= set("xyz"))
        self.assertEqual(len(text), 6)
    def test_rejects_short_text(self):
        with self.assertRaises(ValueError):
            m.BigramLM().train("a")
        model = m.BigramLM(); model.train("ab")
        with self.assertRaises(ValueError):
            model.sample("z", 2)
