"""Tests for game mode pure logic and scoring rules."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modes.game_mode import DRAWING, GUESSING, INTRO, RESULT, SUMMARY, GameSession, matches, normalize
from modes.words import WordBank


class MatchingTests(unittest.TestCase):
    def test_normalize_articles_plurals_punctuation(self):
        self.assertEqual(normalize("A House"), "house")
        self.assertEqual(normalize("an apple!"), "apple")
        self.assertEqual(normalize("the cats"), "cat")
        self.assertEqual(normalize("boxes"), "box")
        self.assertEqual(normalize(""), "")
        self.assertEqual(normalize(None), "")

    def test_exact_and_synonym_matches(self):
        self.assertTrue(matches("house", "house", ["home"]))
        self.assertTrue(matches("home", "house", ["home"]))
        self.assertTrue(matches("automobile", "car", ["automobile", "vehicle"]))
        self.assertFalse(matches("bicycle", "car", ["automobile"]))

    def test_fuzzy_matching_and_discrimination(self):
        # Typo "bycycle" vs "bicycle" (ratio = 12/14 = 0.857 >= 0.85) -> matches
        self.assertTrue(matches("bycycle", "bicycle"))
        # Typo "airpane" vs "airplane" (ratio = 14/15 = 0.933 >= 0.85) -> matches
        self.assertTrue(matches("airpane", "airplane"))
        # "horse" vs "house" (ratio = 8/10 = 0.80 < 0.85) -> MUST NOT match
        self.assertFalse(matches("horse", "house"))

    def test_empty_and_none_do_not_match(self):
        self.assertFalse(matches("", "house"))
        self.assertFalse(matches(None, "house"))


class GameSessionTests(unittest.TestCase):
    def setUp(self):
        self.bank = WordBank(random.Random(100))
        self.session = GameSession(
            bank=self.bank,
            rounds=5,
            draw_seconds=45.0,
            intro_seconds=3.0,
            result_seconds=4.0,
        )

    def test_session_lifecycle_and_timing(self):
        t = 10.0
        self.session.start(now=t)
        self.assertEqual(self.session.state, INTRO)
        self.assertEqual(self.session.round_no, 1)

        # 2.0s in intro -> still INTRO
        self.session.update(now=t + 2.0)
        self.assertEqual(self.session.state, INTRO)

        # 3.0s reached -> DRAWING
        t += 3.0
        self.session.update(now=t)
        self.assertEqual(self.session.state, DRAWING)
        self.assertAlmostEqual(self.session.remaining(now=t), 45.0)

        # Draw for 20s (25s left), finish early with done_drawing
        t += 20.0
        self.assertAlmostEqual(self.session.remaining(now=t), 25.0)
        self.session.done_drawing(now=t)
        self.assertEqual(self.session.state, GUESSING)

        # AI guesses: second guess matches
        # Round 1 word:
        word = self.session.word
        guesses = ["something_else", word, "another_thing"]
        t += 1.0
        res = self.session.submit_guesses(guesses, now=t)

        self.assertEqual(self.session.state, RESULT)
        self.assertTrue(res.matched)
        self.assertEqual(res.match_rank, 2)
        self.assertEqual(res.base_points, 60)  # 2nd guess = 60
        self.assertEqual(res.time_bonus, 50)   # 2 x 25s = 50
        self.assertEqual(res.total_points, 110)
        self.assertEqual(self.session.score, 110)

        # Wait result duration (4s) -> advances to round 2 INTRO
        t += 4.0
        self.session.update(now=t)
        self.assertEqual(self.session.state, INTRO)
        self.assertEqual(self.session.round_no, 2)

    def test_timeout_gives_no_time_bonus(self):
        t = 10.0
        self.session.start(now=t)
        t += 3.0
        self.session.update(now=t)
        self.assertEqual(self.session.state, DRAWING)

        # Let full 45s run out
        t += 45.0
        self.session.update(now=t)
        self.assertEqual(self.session.state, GUESSING)

        # 1st guess matches
        res = self.session.submit_guesses([self.session.word], now=t)
        self.assertEqual(res.base_points, 100)
        self.assertEqual(res.time_bonus, 0)
        self.assertEqual(res.total_points, 100)

    def test_rank_scoring(self):
        t = 0.0
        self.session.start(now=t)
        t += 3.0
        self.session.update(now=t)
        self.session.done_drawing(now=t)

        # 3rd guess match: 30 pts + time bonus
        word = self.session.word
        res = self.session.submit_guesses(["x", "y", word], now=t)
        self.assertEqual(res.base_points, 30)

    def test_full_5_rounds_reaches_summary(self):
        t = 0.0
        self.session.start(now=t)
        for r in range(1, 6):
            self.assertEqual(self.session.round_no, r)
            self.assertEqual(self.session.state, INTRO)
            t += 3.0
            self.session.update(now=t)
            self.assertEqual(self.session.state, DRAWING)
            self.session.done_drawing(now=t)
            self.session.submit_guesses([self.session.word], now=t)
            self.assertEqual(self.session.state, RESULT)
            t += 4.0
            self.session.update(now=t)

        self.assertEqual(self.session.state, SUMMARY)
        self.assertEqual(len(self.session.history), 5)

    def test_friend_mode_manual_judgment(self):
        t = 0.0
        self.session.start(now=t)
        t += 3.0
        self.session.update(now=t)
        self.session.done_drawing(now=t)  # with full 45s remaining

        # Friend judges: Correct
        res = self.session.judge_manual(correct=True, now=t)
        self.assertTrue(res.matched)
        self.assertTrue(res.manual)
        self.assertEqual(res.base_points, 100)
        self.assertEqual(res.time_bonus, 90)  # 2 * 45 = 90
        self.assertEqual(res.total_points, 190)


if __name__ == "__main__":
    unittest.main()
