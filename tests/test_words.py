"""Tests for the word bank."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modes.words import WORDS, WordBank


class WordBankTests(unittest.TestCase):
    def test_bank_size_and_structure(self):
        self.assertGreaterEqual(len(WORDS), 60)
        for word, synonyms in WORDS.items():
            self.assertIsInstance(word, str)
            self.assertTrue(word.strip())
            self.assertIsInstance(synonyms, list)
            # Synonyms are strings
            for syn in synonyms:
                self.assertIsInstance(syn, str)
                self.assertTrue(syn.strip())

    def test_no_repeats_in_session(self):
        bank = WordBank(random.Random(42))
        picked = bank.pick_round_words(5)
        words = [p[0] for p in picked]
        self.assertEqual(len(words), 5)
        self.assertEqual(len(set(words)), 5)

    def test_deterministic_with_seed(self):
        b1 = WordBank(random.Random(12345))
        b2 = WordBank(random.Random(12345))
        self.assertEqual(b1.pick_round_words(5), b2.pick_round_words(5))


if __name__ == "__main__":
    unittest.main()
