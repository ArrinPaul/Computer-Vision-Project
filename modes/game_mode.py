"""Pure logic engine and scoring rules for the drawing guessing game."""

from dataclasses import dataclass, field
import difflib
import re
import string
from typing import List, Optional, Tuple

from modes.words import WordBank

# Game States
INTRO = "intro"
DRAWING = "drawing"
GUESSING = "guessing"
RESULT = "result"
SUMMARY = "summary"
QUIT = "quit"


def normalize(text: Optional[str]) -> str:
    """Normalize word/guess: lowercase, drop punctuation, drop leading articles, simple plural fold."""
    if not text:
        return ""
    t = text.lower().strip()
    # Strip punctuation
    t = t.translate(str.maketrans("", "", string.punctuation))
    t = " ".join(t.split())

    # Drop leading articles ("a ", "an ", "the ")
    for prefix in ("a ", "an ", "the "):
        if t.startswith(prefix):
            t = t[len(prefix) :].strip()
            break

    # Simple plural folding
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("es") and len(t) > 3 and (t.endswith("shes") or t.endswith("ches") or t.endswith("xes") or t.endswith("ses")):
        t = t[:-2]
    elif t.endswith("s") and len(t) > 2 and not t.endswith("ss") and not t.endswith("us"):
        t = t[:-1]

    return t.strip()


def matches(guess: Optional[str], word: str, synonyms: Optional[List[str]] = None, threshold: float = 0.85) -> bool:
    """Check if guess matches target word or synonyms via exact or sequence ratio >= threshold."""
    norm_guess = normalize(guess)
    if not norm_guess:
        return False

    targets = [normalize(word)]
    if synonyms:
        targets.extend(normalize(s) for s in synonyms if s)

    # 1. Exact match against word or any synonym
    for target in targets:
        if norm_guess == target:
            return True

    # 2. Fuzzy match (SequenceMatcher ratio >= threshold)
    for target in targets:
        ratio = difflib.SequenceMatcher(None, norm_guess, target).ratio()
        if ratio >= threshold:
            return True

    return False


@dataclass
class RoundResult:
    round_no: int
    word: str
    synonyms: List[str]
    guesses: List[str]
    matched: bool
    match_rank: Optional[int] = None  # 1, 2, 3 or None
    base_points: int = 0
    time_bonus: int = 0
    total_points: int = 0
    manual: bool = False


class GameSession:
    """State machine governing a 5-round Pictionary-style game session."""

    def __init__(
        self,
        bank: WordBank,
        rounds: int = 5,
        draw_seconds: float = 45.0,
        intro_seconds: float = 3.0,
        result_seconds: float = 4.0,
    ) -> None:
        self.bank = bank
        self.rounds = rounds
        self.draw_seconds = draw_seconds
        self.intro_seconds = intro_seconds
        self.result_seconds = result_seconds

        self.round_words: List[Tuple[str, List[str]]] = []
        self.state: str = INTRO
        self.round_no: int = 1  # 1-based index
        self.word: str = ""
        self.synonyms: List[str] = []
        self.score: int = 0
        self.history: List[RoundResult] = []
        self.last_result: Optional[RoundResult] = None

        self._state_start: float = 0.0
        self._early_done: bool = False
        self._early_remaining: float = 0.0

    def start(self, now: float) -> None:
        """Initialize session and start round 1."""
        self.round_words = self.bank.pick_round_words(self.rounds)
        self.round_no = 1
        self.score = 0
        self.history.clear()
        self.last_result = None
        self._setup_round(now)

    def _setup_round(self, now: float) -> None:
        self.word, self.synonyms = self.round_words[self.round_no - 1]
        self.state = INTRO
        self._state_start = now
        self._early_done = False
        self._early_remaining = 0.0

    def remaining(self, now: float) -> float:
        """Seconds remaining in active drawing phase."""
        if self.state != DRAWING:
            return 0.0
        elapsed = now - self._state_start
        return max(0.0, self.draw_seconds - elapsed)

    def update(self, now: float) -> None:
        """Advance time-based state transitions."""
        if self.state == INTRO:
            if now - self._state_start >= self.intro_seconds:
                self.state = DRAWING
                self._state_start = now
        elif self.state == DRAWING:
            if self.remaining(now) <= 0.0:
                self.state = GUESSING
                self._state_start = now
                self._early_done = False
                self._early_remaining = 0.0
        elif self.state == RESULT:
            if now - self._state_start >= self.result_seconds:
                if self.round_no < self.rounds:
                    self.round_no += 1
                    self._setup_round(now)
                else:
                    self.state = SUMMARY
                    self._state_start = now

    def done_drawing(self, now: float) -> None:
        """Player finished drawing early before timer ran out."""
        if self.state == DRAWING:
            self._early_done = True
            self._early_remaining = self.remaining(now)
            self.state = GUESSING
            self._state_start = now

    def submit_guesses(self, guesses: List[str], now: float) -> RoundResult:
        """Evaluate AI guesses, score round, and transition to RESULT."""
        matched = False
        rank = None
        base_points = 0

        # Guesses list is capped at 3 items
        clean_guesses = guesses[:3] if guesses else []
        for idx, guess in enumerate(clean_guesses):
            if matches(guess, self.word, self.synonyms):
                matched = True
                rank = idx + 1
                base_points = 100 if rank == 1 else (60 if rank == 2 else 30)
                break

        time_bonus = int(2 * round(self._early_remaining)) if (matched and self._early_done) else 0
        total = base_points + time_bonus
        self.score += total

        res = RoundResult(
            round_no=self.round_no,
            word=self.word,
            synonyms=self.synonyms,
            guesses=clean_guesses,
            matched=matched,
            match_rank=rank,
            base_points=base_points,
            time_bonus=time_bonus,
            total_points=total,
            manual=False,
        )
        self.history.append(res)
        self.last_result = res
        self.state = RESULT
        self._state_start = now
        return res

    def judge_manual(self, correct: bool, now: float) -> RoundResult:
        """Manual / friend mode judgment for the current round."""
        base_points = 100 if correct else 0
        time_bonus = int(2 * round(self._early_remaining)) if (correct and self._early_done) else 0
        total = base_points + time_bonus
        self.score += total

        res = RoundResult(
            round_no=self.round_no,
            word=self.word,
            synonyms=self.synonyms,
            guesses=["[Manual judgment]"],
            matched=correct,
            match_rank=1 if correct else None,
            base_points=base_points,
            time_bonus=time_bonus,
            total_points=total,
            manual=True,
        )
        self.history.append(res)
        self.last_result = res
        self.state = RESULT
        self._state_start = now
        return res

    def quit(self) -> None:
        """Abandon session and mark state as QUIT."""
        self.state = QUIT
