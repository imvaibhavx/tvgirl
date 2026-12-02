import re

ASPECTS = {
    "bugs": ["bug", "bugs", "buggy", "crash", "crashes", "crashing", "glitch",
             "glitches", "softlock", "softlocked", "freeze", "freezes", "broken"],
    "performance": ["fps", "lag", "laggy", "stutter", "stuttering", "optimization",
                    "optimized", "performance", "framerate", "ping", "server", "servers"],
    "story": ["story", "plot", "writing", "narrative", "characters", "character",
              "lore", "ending", "dialogue", "quests"],
    "gameplay": ["gameplay", "combat", "mechanics", "controls", "boss", "bosses",
                 "difficulty", "difficult", "grind", "grindy", "levelling",
                 "fun", "easy", "challenging", "repetitive"],
    "graphics": ["graphics", "visuals", "art", "beautiful", "gorgeous", "soundtrack",
                 "music", "animation", "animations"],
    "community": ["community", "toxic", "toxicity", "teammates",
                  "matchmaking", "cheaters", "smurfs", "smurf"],
    "monetization": ["overpriced", "microtransactions", "paywall", "refund",
                     "pay to win", "pay2win", "p2w", "not worth", "waste of money",
                     "greedy", "cash grab"],
}

_PATTERNS = {
    a: re.compile(r"\b(" + "|".join(words) + r")\b", re.IGNORECASE)
    for a, words in ASPECTS.items()
}


def tag_aspects(text):
    # skip checklist-style template reviews (they name every topic without giving an opinion)
    if text.count("🔲") + text.count("✅") >= 3:
        return []
    return [a for a, pat in _PATTERNS.items() if pat.search(text)]