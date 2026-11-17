# Feature 6: "AI guesses your drawing" game

A Pictionary-style game: the app gives you a word, you draw it in the air before the timer runs out,
and Gemini tries to guess it from the picture.

**Size:** large. **Depends on:** 04 (Canvas zoom/pan) and R0 (the game reuses the Canvas screen).
**Needs a working Gemini API key** for the AI judge (the current key is invalid; see CONTEXT.md).
The game must stay playable without it.

## User-facing behavior

* New menu tile **"Game"**.
* **First use:** a consent screen: "To let the AI guess your drawings, each drawing is sent to Google
  (Gemini). Allow?" with Yes / No buttons. The answer is remembered (`ai_drawings_consent`). With
  **No** (or no API key, or no network) the game runs in **friend mode** (below).
* **A game is 5 rounds.** Each round:
  1. *Intro (3 s):* "Round 2 of 5. Draw: **HOUSE**". Big word, countdown tick.
  2. *Drawing (45 s):* the Canvas, with a timer bar and the word shown small at the top. Tools:
     pinch to draw, palm to erase, colours, Undo, Clear, and a **Done** button to finish early. No Back
     mid-round (a **Quit game** button with a confirmation dialog instead).
  3. *Guessing:* "Thinking..." while Gemini looks at the picture (timeout 15 s).
  4. *Result (4 s):* "I think it's: cat... or dog... or house" and "Correct! +142" or "Not this time.
     It was HOUSE".
* **Summary:** total score, per-round list, personal best (`game_high_score`), and buttons Play again /
  Back to menu.
* **Friend mode** (no AI): after the round, the screen shows the word and two buttons, "They got it" and
  "Not this time", so a person judges. Same scoring.

## Scoring

* A guess list from Gemini has up to 3 entries (most likely first). Correct if any entry matches.
* Points: `100` for a first-guess match, `60` for second, `30` for third, plus a **time bonus**
  `2 x seconds remaining` when the drawer pressed Done (0 if the timer ran out). Friend mode: `100` +
  time bonus.
* Matching (deterministic, testable): lowercase; strip punctuation; drop leading articles
  ("a", "an", "the"); simple plural fold ("houses" -> "house"); then the guess matches if it equals the
  target or a listed synonym, or if `difflib.SequenceMatcher` ratio >= 0.85 against any of them.
  Words in the bank carry their synonyms (e.g. "house": home, building; "car": automobile, vehicle).
* Personal best saved in `settings.json` as `game_high_score` (int, validated).

## Non-goals

* Multiplayer over the network, user-supplied word lists, difficulty levels, voice guessing, leader
  boards, drawing replay.
* OCR cheating prevention beyond telling the model to ignore written letters.

## Privacy and safety (requirements)

1. **Consent before any image leaves the machine.** Store `ai_drawings_consent` in `settings.json`
   (tri-state: unset / true / false; validate in `settings.py`). Add a way to revoke it (a key or a menu
   toggle) and mention it in the help text.
2. **The same consent must gate the Canvas "Identify" AI fallback.** Today
   `GestureApp._identify` sends an image to Gemini without asking. Fix this as part of this feature
   (see "Shared change" below) and add a test.
3. The prompt must **not contain the target word** (so the model cannot just echo it) and must not
   include any personal data. Only the picture and a fixed instruction are sent.
4. Disclose it in the README Safety section: drawings are sent to Google when AI judging is allowed.
5. No images are stored by the game. High score is the only persisted data.

## Design

### New files

* `words.py`: `WORDS: Dict[str, List[str]]` (about 80 easy, drawable nouns with synonyms) and
  `WordBank(rng)` that yields words without repeats in one game.
* `game_mode.py`: **pure logic** (state machine + judge), no OpenCV, no network.
* `game_ai.py`: the Gemini guesser (`guess_drawing(image) -> List[str]`), JSON parsing, timeout.
* `screens/game.py`: subclasses (or composes) the Canvas screen; overlays timer, word, dialogs.
* Changes: `settings.py` (`ai_drawings_consent`, `game_high_score`), menu tile (the menu currently has
  four tiles at `k * width // 5`; five tiles need `k * width // 6`), help text, README.

### State machine

```python
INTRO, DRAWING, GUESSING, RESULT, SUMMARY, CONSENT = ...

class GameSession:
    def __init__(self, bank: WordBank, rounds=5, draw_seconds=45, intro_seconds=3, result_seconds=4): ...
    state: str
    round_no: int          # 1-based
    word: str
    score: int
    history: List[RoundResult]
    def start(self, now) -> None
    def remaining(self, now) -> float
    def update(self, now) -> None                  # advances INTRO->DRAWING, DRAWING->GUESSING on timeout,
                                                   # RESULT->next round or SUMMARY
    def done_drawing(self, now) -> None            # DRAWING -> GUESSING (early finish, bonus)
    def submit_guesses(self, guesses: List[str], now) -> RoundResult   # GUESSING -> RESULT
    def judge_manual(self, correct: bool, now) -> RoundResult          # friend mode
    def quit(self) -> None

def normalize(text: str) -> str
def matches(guess: str, word: str, synonyms: List[str]) -> bool
```

All time via `now`; the AI call happens **outside** the session (the screen runs it on a worker thread
and calls `submit_guesses` from the main thread when the result arrives).

### AI guesser (`game_ai.py`)

```python
PROMPT = ("This is a quick sketch from a drawing game. Guess what it shows. Judge only the picture and "
          "ignore any written letters. Reply with JSON only: {\"guesses\": [\"...\", \"...\", \"...\"]} "
          "with at most 3 short, common nouns, most likely first.")
def parse_guesses(text: str) -> List[str]      # strips code fences, finds the first {...}, falls back to lines
def guess_drawing(image_bgr, generate=gemini_client.generate_text) -> List[str]   # raises on API errors
```

* Convert the raster to ink-on-white (see `_identify` for how) and to a PIL image before sending.
* Parse defensively: bad JSON, extra prose, empty list, more than 3 items, non-strings. Cap each guess at
  40 characters and strip control characters.
* Timeout comes from the shared client (15 s). On any failure: result screen says "I couldn't tell"
  (counts as wrong, but **offer friend-mode judging** for that round instead of losing points).

### Screen integration (needs R0)

`GameScreen` reuses everything the Canvas screen already does (drawing, erasing, ink cache, zoom/pan
if 04 is done). It changes: the toolbar (Done, Undo, Clear, colours, Quit game), the overlay (timer,
word, result cards), and at round start it clears the canvas and its undo history. Keep one shared
implementation of drawing/erasing; do not copy the code.

If R0 was **not** done, implement the game as a flag on the Canvas screen instead; that is more
invasive and conflicts with other work, so prefer doing R0 first.

### Async pattern

Same as `GestureApp._identify`: a daemon thread runs `guess_drawing`, stores the result under a lock;
the screen polls it each frame and calls `session.submit_guesses`. If the player quits or the screen
changes, ignore a late result (use a round token). Never block `step()`.

### Sounds

Add cues in `sounds.CUES`: `"round_start"`, `"correct"` (rising), `"wrong"` (falling). Use the existing
`tick` for the last 5 seconds of the timer.

## Tasks

1. `words.py` + `tests/test_words.py` (bank size >= 60, unique words, every entry has a non-empty list
   of synonyms or an explicit empty list, no repeats within a game, deterministic with a seeded
   `random.Random`; **use the stdlib `random`, not `numpy.random`**).
2. `game_mode.py` (`normalize`, `matches`, `GameSession`) + `tests/test_game_mode.py`.
3. `game_ai.py` (`parse_guesses`, `guess_drawing`) + tests with fake `generate`.
4. Settings keys + consent flow + fix for Identify consent + tests.
5. `screens/game.py`, menu tile, sounds, help text; app-level tests with a fake guesser.
6. Render PNGs of every state (consent, intro, drawing, guessing, result, summary) and look at them.
7. README (features, Safety/privacy paragraph, project structure).
8. **Live check** (only if the owner provides a valid key): 10 simple sketches; record accuracy and
   latency in the hand-off. Do not claim accuracy without it.

## Tests

* `normalize`/`matches`: articles, plurals, punctuation, case, synonyms, fuzzy (typo "hause" matches
  "house"), non-matches ("horse" vs "house" must **not** match at 0.85; verify the ratio and adjust the
  threshold only with the numbers in front of you), empty/None input.
* Session flow with a fake clock: intro 3 s -> drawing -> timeout -> guessing; early Done gives a time
  bonus, timeout gives none; rank scoring (100/60/30); 5 rounds then summary; no repeated words;
  `quit` returns to a clean state; high score only updates when beaten.
* `parse_guesses`: valid JSON, fenced JSON, JSON with prose, malformed JSON with lines fallback, empty,
  non-list, very long strings, control characters, more than 3 guesses.
* Consent: no call to the guesser (or to Gemini) happens while consent is unset/false; friend mode is
  used instead; granting consent enables the AI path; Identify also respects consent.
* **No word leak:** the prompt/`generate` call never contains the target word (assert on the captured
  prompt for every word in the bank).
* Failure paths: timeout, exception, blocked response, empty guesses, late result after quit (ignored).
* App level: full 5-round game with a fake guesser and a fake clock; result cards drawn; sounds played;
  `Quit game` asks for confirmation.
* Performance: a drawing frame in the game stays within the canvas budget.
* Sabotage: leak the word into the prompt; skip the consent check; accept the fuzzy match at 0.5; each
  must fail a test.

## Acceptance criteria

- [ ] A full game is playable with AI judging (fake guesser in tests, real key in manual QA) and in
      friend mode.
- [ ] Consent gates **every** image upload, including Identify; revocable; documented.
- [ ] Word never sent to the model; verified by a test over the whole bank.
- [ ] All tests pass, sabotage checks recorded, rendered states reviewed, README updated.
- [ ] Hand-off lists what was **not** verified (real AI accuracy, real-hand drawing comfort).

## Risks and open questions

* **Model accuracy on air-drawn sketches** (wobbly lines) may be low. Mitigation: easy word list, up to 3
  guesses, friend-mode fallback. Measure in the live check; tune the word list, not the scoring.
* **Cost/latency:** one request per round (about 0.3 to 1.5 s typical). No retries beyond one.
* Open: 5 rounds x 45 s default; make both constants of `GameSession` and expose later if asked.
* Open: show the word during drawing? Default yes (it is Pictionary for one player vs the AI).
