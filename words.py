"""Curated word bank of drawable nouns and synonyms for the AI drawing game."""

import random
from typing import Dict, List, Optional, Tuple

WORDS: Dict[str, List[str]] = {
    "house": ["home", "building", "cottage", "cabin"],
    "tree": ["plant", "wood", "oak", "pine"],
    "sun": ["sunlight", "sunshine", "solar", "star"],
    "car": ["automobile", "vehicle", "sedan", "auto"],
    "cat": ["kitten", "kitty", "feline"],
    "dog": ["puppy", "hound", "canine"],
    "boat": ["ship", "sailboat", "yacht", "vessel"],
    "airplane": ["plane", "jet", "aircraft"],
    "apple": ["fruit"],
    "flower": ["blossom", "petal", "rose", "tulip", "daisy"],
    "clock": ["watch", "timepiece", "timer"],
    "chair": ["seat", "stool", "armchair"],
    "table": ["desk", "stand"],
    "star": ["twinkle", "asterisk"],
    "moon": ["crescent"],
    "cloud": ["overcast", "raincloud"],
    "fish": ["goldfish", "salmon", "trout"],
    "bird": ["avian", "sparrow", "eagle", "robin"],
    "cup": ["mug", "teacup", "coffee cup", "glass"],
    "hat": ["cap", "fedora", "beanie"],
    "shoe": ["boot", "sneaker", "footwear", "sandal"],
    "book": ["novel", "textbook", "volume"],
    "key": ["lockpick"],
    "door": ["gate", "doorway", "entrance"],
    "window": ["glass", "pane", "casement"],
    "eye": ["eyeball"],
    "heart": ["love"],
    "smile": ["grin", "happy face", "smiley"],
    "guitar": ["acoustic", "electric guitar"],
    "bicycle": ["bike", "cycle"],
    "umbrella": ["parasol", "rainshade"],
    "spoon": ["teaspoon", "soup spoon"],
    "fork": ["cutlery"],
    "knife": ["blade", "dagger"],
    "bed": ["bunk", "mattress"],
    "lamp": ["light", "lantern", "lampshade"],
    "phone": ["telephone", "smartphone", "cellphone"],
    "camera": ["polaroid", "camcorder"],
    "scissors": ["shears", "clippers"],
    "pencil": ["pen", "crayon", "marker"],
    "mountain": ["hill", "peak", "summit"],
    "pizza": ["pie", "slice"],
    "cake": ["cupcake", "pastry", "birthday cake"],
    "ice cream": ["gelato", "popsicle", "cone"],
    "candle": ["wax", "flame"],
    "bridge": ["overpass", "viaduct"],
    "ladder": ["stepladder", "steps"],
    "bottle": ["flask", "canteen", "jar"],
    "box": ["crate", "carton", "cube"],
    "bell": ["chime", "doorbell"],
    "flag": ["banner", "pennant"],
    "ring": ["band", "diamond ring", "jewelry"],
    "glasses": ["spectacles", "eyewear", "sunglasses"],
    "crown": ["tiara", "coronet"],
    "butterfly": ["moth", "caterpillar"],
    "snake": ["serpent", "viper"],
    "spider": ["arachnid", "cobweb"],
    "leaf": ["foliage", "frond"],
    "mushroom": ["fungus", "toadstool"],
    "egg": ["eggshell"],
    "rainbow": ["spectrum", "arc"],
    "rocket": ["spaceship", "missile"],
    "train": ["locomotive", "railway"],
    "truck": ["lorry", "pickup"],
    "bus": ["coach"],
    "anchor": ["mooring"],
    "balloon": ["inflatable", "hot air balloon"],
    "tent": ["canopy", "teepee"],
    "kite": ["flyer"],
    "sword": ["blade", "saber"],
    "shield": ["buckler"],
    "snail": ["slug"],
    "banana": ["fruit"],
    "bread": ["loaf", "toast", "baguette"],
    "shirt": ["t-shirt", "top", "blouse"],
    "pants": ["trousers", "jeans", "slacks"],
    "sock": ["stocking"],
    "comb": ["brush", "hairbrush"],
    "drum": ["snare", "tambourine"],
    "wheel": ["tire", "rim"],
}


class WordBank:
    """Manages randomized word selection without repeats during a game session."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self.rng = rng if rng is not None else random.Random()
        self.words = dict(WORDS)

    def count(self) -> int:
        return len(self.words)

    def pick_round_words(self, n: int = 5) -> List[Tuple[str, List[str]]]:
        """Pick `n` unique words with their synonyms for a game session."""
        keys = list(self.words.keys())
        if n > len(keys):
            raise ValueError(f"Requested {n} words, but only {len(keys)} available")
        chosen_keys = self.rng.sample(keys, n)
        return [(k, list(self.words[k])) for k in chosen_keys]
