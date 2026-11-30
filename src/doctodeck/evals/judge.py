"""The LLM judge (3.3): a second model scores each card 1 to 5 on four criteria, with the source text alongside.

The 3.2 metrics are deterministic and cheap, but they only see words: they can't tell a faithful card from one
that names the right terms and gets the relationship wrong, or a key idea from trivia. A judge model can, at a
price: it costs a call per deck, and it has biases of its own. Two are designed against here:

- Self-preference: models rate text written by their own family higher. The judge must be a different provider
  from the one that wrote the cards (`check_independent`).
- Untrusted until measured: a judge score means nothing until it has been compared with a human's. `labels.py`
  holds the hand labels and `agreement()` below measures the judge against them (calibration).

One call per deck: the judge sees the source text once and every card with an id, and returns a score per id.
A response that fails the schema, or that skips or invents card ids, is a judge *error* for that deck (no scores),
never a score of 0: a broken judge must not look like a bad deck.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import Field

from doctodeck.llm.contracts import LlmClient, LlmError, LlmErrorCode, LlmRequest, LlmUsage
from doctodeck.models import ApiModel
from doctodeck.pipeline.prompts import INPUT_MARKER


class Criterion(StrEnum):
    FAITHFUL = "faithful"
    ATOMIC = "atomic"
    UNAMBIGUOUS = "unambiguous"
    WORTH = "worth"  # worth remembering


# The anchors for 5, 3 and 1. The judge's system prompt and the hand-labelling sheet both print these, so the
# human and the model score against the same words.
RUBRIC: dict[Criterion, tuple[str, str, str, str]] = {
    Criterion.FAITHFUL: (
        "Faithful to the source",
        "5: everything on the card is stated in the source or follows directly from it",
        "3: mostly right, but blurs, overstates or adds a detail the source doesn't give",
        "1: contradicts the source or invents the fact",
    ),
    Criterion.ATOMIC: (
        "Atomic",
        "5: one fact, one short answer",
        "3: two closely linked facts, or an answer longer than the fact needs",
        "1: a list or an overview packing several facts into one answer",
    ),
    Criterion.UNAMBIGUOUS: (
        "Unambiguous",
        "5: the question has one clear answer a learner could give without seeing the deck",
        "3: a learner could reasonably give a different correct answer",
        '1: vague; many answers fit, or it leans on context the learner won\'t have ("in the text")',
    ),
    Criterion.WORTH: (
        "Worth remembering",
        "5: a key idea of the document",
        "3: true and on topic, but a secondary detail",
        "1: trivia, setup, or something about the document itself rather than its subject",
    ),
}

RUBRIC_VERSION = "r1"  # bump when RUBRIC or the prompt changes, so old judgements aren't compared with new ones


def rubric_text() -> str:
    lines = []
    for criterion, (title, *anchors) in RUBRIC.items():
        lines.append(f"- {criterion} ({title}): 1 to 5.")
        lines += [f"    {anchor}" for anchor in anchors]
    return "\n".join(lines)


JUDGE_SYSTEM = f"""\
You are a strict reviewer of spaced-repetition flashcards. For each card you get, judge it against the source
text on four criteria, each scored 1 to 5 (2 and 4 fall between the anchors):
{rubric_text()}
Judge each card on its own. Write the reason first, in one or two sentences, then the scores.
Answer only with JSON that matches the required schema, with exactly one entry for every card id you were given."""


# ---------- What the judge is sent and answers ----------


class JudgeCardInput(ApiModel):
    card_id: int
    front: str
    back: str


class JudgePromptInput(ApiModel):
    source_title: str
    source_text: str
    cards: list[JudgeCardInput]


class CardScore(ApiModel):
    # Field(ge, le) here, unlike the card schema: a score out of range is a broken judgement to reject, not a
    # value to clamp, and the plan says a rejected judgement is an error, never a 0.
    card_id: int = Field(description="The cardId from the input.")
    reason: str = Field(description="One or two sentences on the card's main strength or problem.")
    faithful: int = Field(ge=1, le=5, description="Faithful to the source, 1 to 5.")
    atomic: int = Field(ge=1, le=5, description="Atomic, 1 to 5.")
    unambiguous: int = Field(ge=1, le=5, description="Unambiguous, 1 to 5.")
    worth: int = Field(ge=1, le=5, description="Worth remembering, 1 to 5.")

    def score(self, criterion: Criterion) -> int:
        return getattr(self, criterion.value)


class JudgeOutput(ApiModel):
    cards: list[CardScore]


def judge_request(data: JudgePromptInput) -> LlmRequest[JudgeOutput]:
    prompt = f"""\
Score every card below against the source text. Card ids are given in the input; use them unchanged.

{INPUT_MARKER}
{data.model_dump_json(by_alias=True)}"""
    return LlmRequest("judge", JUDGE_SYSTEM, prompt, JudgeOutput)


def demo_judgement(data: JudgePromptInput) -> JudgeOutput:
    """The fake's answer: a 3 on every criterion. Tests script real-looking judgements with `returns()`."""
    return JudgeOutput(
        cards=[
            CardScore(card_id=c.card_id, reason="Demo judgement.", faithful=3, atomic=3, unambiguous=3, worth=3)
            for c in data.cards
        ]
    )


# ---------- Judging ----------


class JudgeNotIndependent(Exception):
    """The judge would score cards its own provider wrote (self-preference bias)."""


def check_independent(judge: LlmClient, generators: set[str]) -> None:
    """A real judge must not share a provider with any card's generator. The fake may judge the fake (tests)."""
    if judge.is_real and judge.provider in generators:
        raise JudgeNotIndependent(
            f"The judge ({judge.provider}) wrote some of these cards; use another provider as the judge."
        )


@dataclass(frozen=True)
class Card:
    """A card to judge: its id within the batch and its text."""

    card_id: int
    front: str
    back: str


@dataclass(frozen=True)
class Judgement:
    """One deck's judgement: scores by card id, or the error that stopped it. Never both."""

    scores: dict[int, CardScore]
    usage: LlmUsage | None = None
    error_code: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_code is None


# A judge that can't be reached stops the caller (as in the runner); one that answers badly is a judgement error.
JUDGE_ERRORS = frozenset({LlmErrorCode.INVALID_OUTPUT, LlmErrorCode.REFUSED, LlmErrorCode.TRUNCATED})


async def judge_cards(judge: LlmClient, source_title: str, source_text: str, cards: Sequence[Card]) -> Judgement:
    """Score `cards` in one call. Outages (rate limit, timeout, cap) raise LlmError for the caller to stop on."""
    if not cards:
        return Judgement(scores={})
    request = judge_request(
        JudgePromptInput(
            source_title=source_title,
            source_text=source_text,
            cards=[JudgeCardInput(card_id=c.card_id, front=c.front, back=c.back) for c in cards],
        )
    )
    try:
        result = await judge.complete(request)
    except LlmError as ex:
        if ex.code not in JUDGE_ERRORS:
            raise
        return Judgement(scores={}, error_code=ex.code, error_message=ex.message)

    scores = {score.card_id: score for score in result.data.cards}
    sent = {card.card_id for card in cards}
    returned = [score.card_id for score in result.data.cards]
    if len(returned) != len(set(returned)) or set(returned) != sent:
        missing, extra = sorted(sent - set(returned)), sorted(set(returned) - sent)
        message = f"The judge's card ids don't match the cards sent (missing {missing}, unknown {extra}"
        message += ", repeated)" if len(returned) != len(set(returned)) else ")"
        return Judgement(scores={}, usage=result.usage, error_code=LlmErrorCode.INVALID_OUTPUT, error_message=message)
    return Judgement(scores=scores, usage=result.usage)


# ---------- Agreement with a human (calibration) ----------

PASS_SCORE = 4  # a card "passes" a criterion at 4 or 5


class CriterionAgreement(ApiModel):
    criterion: Criterion
    cards: int
    exact: float  # same score
    within_one: float  # scores at most 1 apart
    mean_abs_diff: float
    mean_human: float
    mean_judge: float
    # Cohen's kappa on pass/fail (>= PASS_SCORE): agreement beyond what two raters with these pass rates would
    # reach by chance. None when chance agreement is total (both raters gave every card the same verdict).
    pass_kappa: float | None


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """κ = (observed - chance) / (1 - chance), for two raters giving yes/no to the same items."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def agreement(pairs: Sequence[tuple[dict[Criterion, int], dict[Criterion, int]]]) -> list[CriterionAgreement]:
    """`pairs` = (human scores, judge scores) per card. One row per criterion."""
    rows = []
    for criterion in Criterion:
        human = [h[criterion] for h, _ in pairs]
        judge = [j[criterion] for _, j in pairs]
        n = len(pairs)
        diffs = [abs(h - j) for h, j in zip(human, judge, strict=True)]
        rows.append(
            CriterionAgreement(
                criterion=criterion,
                cards=n,
                exact=sum(d == 0 for d in diffs) / n if n else 0.0,
                within_one=sum(d <= 1 for d in diffs) / n if n else 0.0,
                mean_abs_diff=sum(diffs) / n if n else 0.0,
                mean_human=sum(human) / n if n else 0.0,
                mean_judge=sum(judge) / n if n else 0.0,
                pass_kappa=cohen_kappa([h >= PASS_SCORE for h in human], [j >= PASS_SCORE for j in judge]),
            )
        )
    return rows
