import difflib
import math
from typing import Dict, List, Tuple

_BIGRAM: Dict[Tuple[str, str], float] = {
    ("t", "h"): 0.0356, ("h", "e"): 0.0307, ("i", "n"): 0.0243,
    ("e", "r"): 0.0205, ("a", "n"): 0.0199, ("r", "e"): 0.0185,
    ("o", "n"): 0.0176, ("e", "n"): 0.0155, ("a", "t"): 0.0149,
    ("e", "s"): 0.0140, ("n", "d"): 0.0138, ("t", "i"): 0.0134,
    ("s", "t"): 0.0130, ("o", "r"): 0.0128, ("n", "t"): 0.0128,
    ("e", "d"): 0.0127, ("e", "a"): 0.0125, ("o", "u"): 0.0123,
    ("s", "e"): 0.0120, ("h", "a"): 0.0113, ("a", "l"): 0.0110,
    ("i", "s"): 0.0107, ("e", "t"): 0.0106, ("l", "e"): 0.0105,
    ("o", "f"): 0.0103, ("o", "t"): 0.0101, ("h", "i"): 0.0100,
    ("a", "r"): 0.0099, ("r", "o"): 0.0098, ("r", "i"): 0.0095,
    ("t", "e"): 0.0094, ("w", "a"): 0.0090, ("i", "o"): 0.0089,
    ("l", "l"): 0.0088, ("l", "y"): 0.0086, ("n", "g"): 0.0085,
    ("a", "s"): 0.0084, ("v", "e"): 0.0082, ("u", "s"): 0.0081,
    ("i", "t"): 0.0080, ("a", "i"): 0.0079, ("o", "w"): 0.0077,
    ("c", "o"): 0.0076, ("w", "i"): 0.0075, ("r", "a"): 0.0074,
    ("t", "r"): 0.0073, ("p", "r"): 0.0072, ("m", "e"): 0.0071,
    ("s", "s"): 0.0070, ("o", "c"): 0.0069, ("d", "e"): 0.0068,
    ("t", "a"): 0.0067, ("n", "e"): 0.0066, ("a", "d"): 0.0065,
    ("g", "h"): 0.0064, ("s", "h"): 0.0063, ("f", "o"): 0.0062,
    ("i", "c"): 0.0061, ("b", "e"): 0.0060, ("h", "o"): 0.0059,
    ("o", "l"): 0.0058, ("c", "h"): 0.0057, ("t", "t"): 0.0056,
    ("i", "l"): 0.0055, ("c", "e"): 0.0054, ("u", "n"): 0.0053,
    ("m", "a"): 0.0052, ("g", "e"): 0.0051, ("i", "v"): 0.0050,
    ("o", "m"): 0.0049, ("p", "e"): 0.0048, ("l", "i"): 0.0047,
    ("w", "h"): 0.0046, ("f", "r"): 0.0045, ("a", "c"): 0.0044,
    ("a", "k"): 0.0043, ("i", "e"): 0.0042, ("u", "r"): 0.0041,
    ("l", "d"): 0.0040, ("p", "a"): 0.0039, ("e", "l"): 0.0038,
    ("e", "c"): 0.0037, ("w", "o"): 0.0036, ("a", "g"): 0.0035,
    ("e", "p"): 0.0034, ("n", "c"): 0.0033, ("d", "i"): 0.0032,
    ("s", "o"): 0.0031, ("r", "s"): 0.0030, ("u", "t"): 0.0029,
    ("n", "o"): 0.0028, ("t", "o"): 0.0027, ("i", "g"): 0.0026,
    ("b", "l"): 0.0025, ("s", "i"): 0.0024, ("e", "w"): 0.0023,
}

_VOCAB: List[str] = [
    "the", "and", "that", "have", "for", "not", "with", "you", "this",
    "but", "his", "from", "they", "she", "what", "there", "been", "one",
    "has", "would", "her", "all", "will", "were", "when", "your", "him",
    "see", "can", "more", "word", "than", "about", "out", "may", "use",
    "how", "its", "two", "our", "way", "many", "then", "them", "now",
    "come", "new", "some", "could", "other", "time", "these", "look",
    "do", "go", "am", "an", "as", "at", "be", "by", "if", "in",
    "is", "it", "me", "my", "no", "of", "on", "or", "so", "to",
    "up", "we", "yes", "ok", "hi",
    "hello", "thank", "thanks", "please", "sorry", "good", "great",
    "bad", "help", "stop", "eat", "drink", "where", "love", "more",
    "sign", "name", "work", "home", "play", "read", "write", "learn",
    "understand", "know", "think", "want", "need", "like", "make",
    "take", "give", "tell", "ask", "find", "happen", "show", "feel",
    "put", "bring", "try", "call", "keep", "let", "begin", "talk",
    "turn", "start", "open", "walk", "wait", "stay", "watch",
    "morning", "evening", "night", "today", "tomorrow", "yesterday",
    "water", "food", "house", "family", "friend", "school", "hospital",
    "blue", "green", "red", "white", "black", "yellow", "orange", "pink",
    "happy", "sad", "angry", "tired", "sick", "fine", "hungry", "thirsty",
    "big", "small", "fast", "slow", "hot", "cold", "old",
    "man", "woman", "boy", "girl", "baby", "mother", "father", "brother",
    "sister", "teacher", "student", "doctor", "nurse", "police",
    "cat", "dog", "bird", "fish", "tree", "flower", "rain", "sun",
    "car", "bus", "train", "plane", "boat", "book", "paper", "phone",
    "computer", "table", "chair", "door", "window", "floor", "wall",
]


def _score_word(word: str) -> float:
    w = word.lower()
    if len(w) < 2:
        return -14.0
    total = 0.0
    for i in range(len(w) - 1):
        total += math.log(_BIGRAM.get((w[i], w[i + 1]), 1e-6))
    return total / (len(w) - 1)


def suggest(letters: List[str], n: int = 5, cutoff: float = 0.35) -> List[Dict]:
    query = "".join(letters).lower()
    if not query:
        return []

    raw_matches = difflib.get_close_matches(query, _VOCAB, n=n * 4, cutoff=cutoff)
    if not raw_matches:
        raw_matches = difflib.get_close_matches(query, _VOCAB, n=n * 2, cutoff=max(0.1, cutoff - 0.2))

    scored = []
    for word in raw_matches:
        sim        = difflib.SequenceMatcher(None, query, word).ratio()
        ng_norm    = max(0.0, min(1.0, (_score_word(word) + 14.0) / 12.0))
        weight_sim = 0.6 + 0.1 * max(0, 4 - len(query))
        combined   = weight_sim * sim + (1.0 - weight_sim) * ng_norm
        scored.append({
            "word":           word,
            "similarity":     round(sim, 4),
            "ngram_score":    round(ng_norm, 4),
            "combined_score": round(combined, 4),
        })

    scored.sort(key=lambda x: x["combined_score"], reverse=True)
    return scored[:n]


def score_sentence(sentence: str) -> float:
    words = sentence.lower().split()
    if not words:
        return 0.0
    scores = [max(0.0, min(1.0, (_score_word(w) + 14.0) / 12.0)) for w in words]
    return round(sum(scores) / len(scores), 4)
