"""Tests for game AI guesser and parsing."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modes.game_ai import PROMPT, guess_drawing, parse_guesses
from modes.words import WORDS


class GameAITests(unittest.TestCase):
    def test_prompt_never_leaks_target_words(self):
        """The static PROMPT must never leak any target words from the dictionary."""
        prompt_lower = PROMPT.lower()
        for word in WORDS:
            # Word must not appear as an independent word in prompt
            # e.g. "cat", "dog", "house", "car"
            words_in_prompt = prompt_lower.replace(".", " ").replace(",", " ").split()
            self.assertNotIn(
                word.lower(),
                words_in_prompt,
                f"Leaked target word '{word}' found in AI guessing PROMPT!",
            )

    def test_parse_guesses_valid_json(self):
        text = '{"guesses": ["house", "building", "cabin"]}'
        self.assertEqual(parse_guesses(text), ["house", "building", "cabin"])

    def test_parse_guesses_code_fenced(self):
        text = '```json\n{"guesses": ["cat", "dog", "fox"]}\n```'
        self.assertEqual(parse_guesses(text), ["cat", "dog", "fox"])

    def test_parse_guesses_with_prose(self):
        text = 'Here is what I think the drawing shows:\n{"guesses": ["apple", "orange"]}\nHope this helps!'
        self.assertEqual(parse_guesses(text), ["apple", "orange"])

    def test_parse_guesses_lines_fallback(self):
        text = "1. Car\n2. Truck\n3. Bus"
        self.assertEqual(parse_guesses(text), ["Car", "Truck", "Bus"])

    def test_parse_guesses_caps_and_cleans(self):
        long_str = "a" * 100
        text = f'{{"guesses": ["{long_str}", "clean_noun", "another", "fourth_extra"]}}'
        guesses = parse_guesses(text)
        self.assertEqual(len(guesses), 3)  # Capped at 3
        self.assertEqual(len(guesses[0]), 40)  # Capped at 40 chars
        self.assertEqual(guesses[1], "clean_noun")

    def test_parse_guesses_empty_and_garbage(self):
        self.assertEqual(parse_guesses(""), [])
        self.assertEqual(parse_guesses(None), [])
        self.assertEqual(parse_guesses("   "), [])
        self.assertEqual(parse_guesses("{invalid json}"), [])

    def test_guess_drawing_with_mock_generate(self):
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)

        def mock_generate(contents):
            self.assertEqual(contents[0], PROMPT)
            return '{"guesses": ["sailboat", "ship"]}'

        result = guess_drawing(dummy_img, generate_fn=mock_generate)
        self.assertEqual(result, ["sailboat", "ship"])


if __name__ == "__main__":
    unittest.main()
