"""The answer-leak rule on real cards: every card below was written by Claude Haiku 5.5 in the 2026-11-29 golden-set
runs and flagged ANSWER_LEAK by the old rule (any 7+ letter answer word found in the question)."""

import pytest

from doctodeck.pipeline.models import QualityFlag
from doctodeck.pipeline.quality_gate import evaluate


def leaks(front: str, back: str) -> bool:
    return QualityFlag.ANSWER_LEAK in evaluate(front, back, [])[1]


NOT_LEAKS = [
    ("How does no-cache differ from no-store?",
     "no-cache lets a cache store the response but requires revalidation before every use; no-store forbids storing it at all."),  # noqa: E501
    ("How does private differ from public in controlling which caches may store a response?",
     "private allows only the user's browser to store it; public allows shared caches to store it even with credentials."),  # noqa: E501
    ("How does s-maxage differ from max-age?", "s-maxage sets freshness only for shared caches such as a CDN and overrides max-age there."),  # noqa: E501
    ("What is the difference between a private cache and a shared cache?",
     "A private cache (such as a browser's) serves one user; a shared cache (such as a CDN or proxy) serves many users."),  # noqa: E501
    ("What does the Cache-Control max-age=600 directive tell a cache?",
     "The response stays fresh for 600 seconds after it was generated, so the cache may serve it without contacting the server."),  # noqa: E501
    ("How many consuls were elected each year, and why could neither rule alone?",
     "Two consuls were elected yearly; each could veto the other, so neither could rule alone."),
    ("What power did the tribunes of the plebs have over magistrates?", "They could veto acts of magistrates that harmed plebeians."),  # noqa: E501
    ("In what year did Hannibal destroy a much larger Roman army at Cannae?",
     "216 BC, during the Second Punic War, after Hannibal crossed the Alps in 218 BC."),
    ("In what year did Rome destroy the city of Carthage, ending the third Punic War?", "146 BC, at the end of the third war against Carthage."),  # noqa: E501
    ("What balance does 1,000 at 5% for 10 years reach compounded monthly?", "1,647.01 with monthly compounding (n = 12)."),  # noqa: E501
    ("In compound interest, what happens to the interest earned each period?",
     "It is added to the balance and itself earns interest, so the balance grows faster every year."),
    ("Why does a right-table condition in WHERE break a left join, and where should it go instead?",
     "NULL never satisfies a comparison, so it removes unmatched rows; put the condition in the ON clause to keep every left row."),  # noqa: E501
    ("In plants, where in the chloroplast are the thylakoid membranes located?",
     "Stacks of flattened membrane sacs called thylakoids, surrounded by a fluid called the stroma"),
]  # fmt: skip

LEAKS = [
    # The one real leak among the old rule's flags:
    ("With Cache-Control: max-age=600, for how many seconds does a stored response stay fresh?",
     "600 seconds after the response was generated, during which a cache may serve it without contacting the server."),
    ("Which directive, no-store, forbids storing a response?", "no-store."),
    ("Which body, the Senate, controlled finance and foreign policy?", "The Senate controlled finance and foreign policy."),  # noqa: E501
    ("How many consuls were there? Two consuls were elected each year.", "Two consuls."),
]  # fmt: skip


@pytest.mark.parametrize(("front", "back"), NOT_LEAKS, ids=[f[:40] for f, _ in NOT_LEAKS])
def test_a_card_that_shares_words_with_its_question_is_not_a_leak(front, back):
    assert not leaks(front, back)


@pytest.mark.parametrize(("front", "back"), LEAKS, ids=[f[:40] for f, _ in LEAKS])
def test_a_card_whose_question_gives_the_answer_is_a_leak(front, back):
    assert leaks(front, back)


def test_a_number_in_the_question_is_a_leak_only_when_the_question_asks_for_a_number():
    assert leaks("For how many seconds does max-age=600 keep a response fresh?", "600.")
    assert not leaks("What does max-age=600 mean?", "Fresh for 600 seconds; after that the cache revalidates.")
