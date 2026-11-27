"""AI guessing integration using Google Gemini Vision for the drawing game."""

import json
import re
from typing import Any, Callable, List, Optional

import cv2
import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from voice import gemini_client
except ImportError:
    gemini_client = None


PROMPT = (
    "This is a quick sketch from a drawing game. Guess what it shows. Judge only the picture and "
    "ignore any written letters. Reply with JSON only: {\"guesses\": [\"...\", \"...\", \"...\"]} "
    "with at most 3 short, common nouns, most likely first."
)


def _clean_guess_item(item: Any) -> Optional[str]:
    """Validate, clean, and cap a single guess item."""
    if not isinstance(item, str):
        return None
    # Strip non-printable / control characters
    s = "".join(ch for ch in item if ch.isprintable()).strip()
    # Remove leading numbering like "1. ", "1) ", "- "
    s = re.sub(r"^[\d\.\-\)\*]+\s*", "", s).strip()
    if not s:
        return None
    # Cap at 40 characters
    return s[:40]


def parse_guesses(text: Optional[str]) -> List[str]:
    """Parse guess list from AI response text defensively."""
    if not text or not isinstance(text, str):
        return []

    cleaned_text = text.strip()

    # 1. Strip markdown code fences if present
    if "```" in cleaned_text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned_text)
        if match:
            cleaned_text = match.group(1).strip()

    # 2. Try JSON extraction
    json_start = cleaned_text.find("{")
    json_end = cleaned_text.rfind("}")
    if json_start != -1 and json_end != -1 and json_end > json_start:
        json_str = cleaned_text[json_start : json_end + 1]
        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and "guesses" in data and isinstance(data["guesses"], list):
                guesses = []
                for item in data["guesses"]:
                    g = _clean_guess_item(item)
                    if g and g not in guesses:
                        guesses.append(g)
                    if len(guesses) >= 3:
                        break
                if guesses:
                    return guesses
        except Exception:
            pass

    # 3. Fallback: line-by-line extraction
    guesses = []
    for line in cleaned_text.splitlines():
        line = line.strip()
        # Skip json braces/keys or malformed json fragments
        if any(c in line for c in "{}[]") or '"guesses"' in line or "invalid" in line.lower():
            continue
        # Strip quotes and commas
        line = line.strip('", \t')
        g = _clean_guess_item(line)
        if g and g not in guesses:
            guesses.append(g)
        if len(guesses) >= 3:
            break

    return guesses[:3]


def prepare_drawing_image(strokes_bgr: np.ndarray) -> Any:
    """Composite strokes onto a solid white background and convert to PIL Image."""
    if strokes_bgr is None or strokes_bgr.size == 0:
        raise ValueError("Invalid image for drawing analyzer")

    # Ink on white reads better for the model
    picture = np.full_like(strokes_bgr, 255)
    mask = strokes_bgr.any(axis=2)
    picture[mask] = strokes_bgr[mask]

    image_rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    if Image is not None:
        return Image.fromarray(image_rgb)
    return image_rgb


def guess_drawing(
    image_bgr: np.ndarray,
    generate_fn: Optional[Callable[[list], str]] = None,
) -> List[str]:
    """Send drawing image to Gemini and return parsed guess list.
    
    Args:
        image_bgr: drawing strokes in BGR format.
        generate_fn: optional function accepting [prompt, pil_image] returning str.
        
    Returns:
        List of up to 3 guessed nouns.
    """
    pil_image = prepare_drawing_image(image_bgr)

    if generate_fn is not None:
        raw_text = generate_fn([PROMPT, pil_image])
    else:
        if gemini_client is None or not gemini_client.is_available():
            raise RuntimeError("Gemini client is not available")
        raw_text = gemini_client.generate_text([PROMPT, pil_image])

    return parse_guesses(raw_text)
