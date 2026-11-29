"""Deterministic checks on every generated card: no second LLM call, just rules.

Mirrors AnkiX's `BulkCardGenerationService.EvaluateCardQuality`. The prompt tells the model these rules;
this gate checks it actually followed them. Layer 3 adds an LLM judge on top and measures both.
"""

import re
from collections.abc import Iterable

from doctodeck.pipeline.models import QualityFlag, QualityScore

MAX_FRONT_LENGTH = 150
MAX_BACK_LENGTH = 250
DUPLICATE_SIMILARITY = 0.80

# Any one of these makes a card "Needs Review" on its own.
CRITICAL_FLAGS = frozenset({QualityFlag.EMPTY_FRONT, QualityFlag.EMPTY_BACK, QualityFlag.BACK_TOO_LONG})

_QUESTION_STARTS = tuple(
    word.lower()
    for word in (
        "What", "How", "Why", "When", "Where", "Which", "Who",
        "Define", "Explain", "Describe", "Compare", "Identify", "Name",
    )
)  # fmt: skip
# Words that carry no answer on their own: an answer made only of these and of the question's words says nothing new.
_COMMON_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "of", "to", "in", "on", "at", "by", "for", "from",
    "with", "without", "into", "onto", "over", "under", "as", "than", "then", "is", "are", "was", "were", "be",
    "been", "being", "am", "do", "does", "did", "has", "have", "had", "can", "could", "may", "might", "must",
    "shall", "should", "will", "would", "it", "its", "this", "that", "these", "those", "there", "here", "which",
    "what", "who", "whom", "whose", "when", "where", "why", "how", "not", "only", "also", "just", "very", "each",
    "every", "any", "all", "some", "both", "either", "neither", "one", "ones", "such", "same", "other", "another",
    "more", "most", "less", "least", "much", "many", "about", "after", "before", "during", "while", "because",
    "through", "between", "against",
})  # fmt: skip
_WORDS = re.compile(r"\w+(?:[-']\w+)*")  # keeps max-age, no-store and If-None-Match whole
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# A question that asks for a quantity, so a number given in the question can be the answer itself.
_ASKS_FOR_A_NUMBER = re.compile(
    r"\b(how (many|much|long|often|old|far)|what (year|number|percentage|percent|amount|rate))\b", re.IGNORECASE
)
_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def evaluate(front: str, back: str, earlier_fronts: Iterable[str]) -> tuple[QualityScore, list[QualityFlag]]:
    """Score one card. `earlier_fronts` are the cards already accepted in this batch (duplicate check)."""
    flags: list[QualityFlag] = []

    if not front:
        flags.append(QualityFlag.EMPTY_FRONT)
    if not back:
        flags.append(QualityFlag.EMPTY_BACK)
    if len(front) > MAX_FRONT_LENGTH:
        flags.append(QualityFlag.FRONT_TOO_LONG)
    if len(back) > MAX_BACK_LENGTH:
        flags.append(QualityFlag.BACK_TOO_LONG)

    # A good cue is a real question: long enough, and either has a "?" or starts like one.
    if front and (len(front) < 15 or ("?" not in front and not front.lower().startswith(_QUESTION_STARTS))):
        flags.append(QualityFlag.AMBIGUOUS_CUE)

    if front and back and _leaks_answer(front, back):
        flags.append(QualityFlag.ANSWER_LEAK)

    normalized = _normalize(front)
    if len(normalized) > 10 and any(_is_near_duplicate(normalized, _normalize(other)) for other in earlier_fronts):
        flags.append(QualityFlag.POSSIBLE_DUPLICATE)

    if not flags:
        score = QualityScore.EXCELLENT
    elif len(flags) == 1 and flags[0] not in CRITICAL_FLAGS:
        score = QualityScore.GOOD
    else:
        score = QualityScore.NEEDS_REVIEW
    return score, flags


def _leaks_answer(front: str, back: str) -> bool:
    """True when the question already gives the answer away. Two ways:

    1. The answer adds no new information: every content word in it is already in the question (an answer
       found whole in the question is the extreme case). "What is the stroma, the fluid around thylakoids?" →
       "The stroma."
    2. The question asks for a number and already contains the answer's first one. "With max-age=600, for how
       many seconds does it stay fresh?" → "600 seconds."

    Sharing words is not a leak. A good answer restates its subject ("How does no-cache differ from no-store?" →
    "no-cache lets a cache store…"); the rule ported from AnkiX flagged any 7+ letter answer word found in the
    question, which flagged most comparison cards (2026-11-29: 35% of Claude's v2 cards, about one real leak)."""
    front_folded, back_folded = front.casefold(), back.casefold()
    if back_folded in front_folded:
        return True

    known = {_stem(word) for word in _WORDS.findall(front_folded)}
    new = [w for w in _WORDS.findall(back_folded) if w not in _COMMON_WORDS and _stem(w) not in known]
    if not new:
        return True

    numbers = _NUMBER.findall(back)
    return bool(numbers and _ASKS_FOR_A_NUMBER.search(front) and numbers[0] in _NUMBER.findall(front))


def _stem(word: str) -> str:
    """Plural to singular, roughly: "consuls" and "consul" are the same word here."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _normalize(text: str) -> str:
    return _SPACES.sub(" ", _NON_WORD.sub("", text.lower())).strip()


def _is_near_duplicate(a: str, b: str) -> bool:
    """Jaccard similarity of the two word sets: shared words / all distinct words."""
    if len(b) <= 10:
        return False
    if a == b:
        return True
    words_a, words_b = set(a.split(" ")), set(b.split(" "))
    return len(words_a & words_b) / len(words_a | words_b) >= DUPLICATE_SIMILARITY
