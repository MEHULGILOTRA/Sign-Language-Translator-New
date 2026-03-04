from __future__ import annotations

import difflib
from typing import Optional

_COMMON_WORDS: list[str] = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
    "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
    "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come",
    "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because",
    "any", "these", "give", "day", "most", "us", "great", "between", "need",
    "large", "often", "hand", "high", "place", "hold", "turn", "help", "stop",
    "call", "feel", "keep", "let", "put", "mean", "become", "leave", "show",
    "hear", "play", "run", "move", "live", "believe", "bring", "happen",
    "write", "provide", "sit", "stand", "lose", "pay", "meet", "include",
    "continue", "set", "learn", "change", "lead", "understand", "watch", "follow",
    "create", "open", "seem", "together", "next", "white", "children", "begin",
    "got", "walk", "example", "group", "always", "music", "those", "both",
    "book", "letter", "until", "river", "car", "feet", "care", "second",
    "enough", "plain", "girl", "young", "ready", "above", "ever", "red",
    "list", "talk", "bird", "soon", "body", "dog", "family", "song",
    "door", "product", "black", "short", "class", "wind", "question",
    "complete", "ship", "area", "half", "rock", "order", "fire",
    "south", "problem", "piece", "told", "knew", "pass", "since", "top", "whole",
    "king", "space", "heard", "best", "hour", "better", "true", "during",
    "hundred", "five", "remember", "step", "early", "west", "ground",
    "interest", "reach", "fast", "sing", "listen", "six", "table",
    "travel", "less", "morning", "ten", "simple", "several", "toward",
    "war", "lay", "against", "pattern", "slow", "center", "love", "person",
    "money", "serve", "appear", "road", "map", "rain", "rule", "govern",
    "pull", "cold", "notice", "voice", "unit", "power", "town", "fine",
    "drive", "contain", "front", "teach", "week", "final", "gave",
    "green", "quick", "develop", "ocean", "warm", "free", "minute", "strong",
    "special", "mind", "behind", "clear", "tail", "produce", "fact", "street",
    "inch", "multiply", "nothing", "course", "stay", "wheel", "full", "force",
    "blue", "object", "decide", "surface", "deep", "moon", "island", "foot",
    "system", "busy", "test", "record", "boat", "common", "gold", "possible",
    "plane", "instead", "star", "box", "field", "rest", "correct",
    "color", "light", "fly", "fall", "cry", "dark", "machine", "note", "wait",
    "plan", "figure", "able", "pound", "done", "beauty", "stood",
    "hello", "thank", "please", "sorry", "yes", "love", "bad", "more",
    "eat", "drink", "where", "here", "going", "name", "age", "home",
    "school", "friend", "mother", "father", "sister", "brother",
    "water", "food", "house", "city", "country", "world", "number",
    "again", "animal", "point", "small", "off", "away",
]

_WORD_SET: list[str] = sorted(set(w.upper() for w in _COMMON_WORDS), key=len)


class SpellService:

    def correct(self, letters: list[str], n_suggestions: int = 3, cutoff: float = 0.55) -> list[dict]:
        if not letters:
            return []
        typed   = "".join(letters).upper()
        matches = difflib.get_close_matches(typed, _WORD_SET, n=n_suggestions, cutoff=cutoff)
        results = [
            {"word": m, "score": round(difflib.SequenceMatcher(None, typed, m).ratio(), 3), "original": typed}
            for m in matches
        ]
        results.sort(key=lambda x: -x["score"])
        return results

    def best_match(self, letters: list[str], cutoff: float = 0.55) -> Optional[str]:
        results = self.correct(letters, n_suggestions=1, cutoff=cutoff)
        return results[0]["word"] if results else None


_spell_instance: Optional[SpellService] = None


def get_spell_service() -> SpellService:
    global _spell_instance
    if _spell_instance is None:
        _spell_instance = SpellService()
    return _spell_instance
