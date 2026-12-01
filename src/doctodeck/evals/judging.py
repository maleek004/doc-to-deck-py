"""Judging a whole eval run (3.3): every deck of a run file through the calibrated judge, one call per document.

A judgement file sits beside the run it judges, in its own folder (git-ignored like the runs):

    evals/judgements/<run id>.<judge provider>.jsonl

    {"kind": "judge", ...}     the header: which run, which judge (provider, model), which rubric
    {"kind": "deck", ...}      one per judged document: a score per card (cardId = the card's index in the deck),
                               or the judge error that stopped it
    {"kind": "stopped", ...}   only if the judge became unreachable: where and why

The run file itself is never written to: a run is the experiment, a judgement is one opinion of it, and the same
run can be judged again by another judge or rubric. Running the command again on the same run and judge carries
on where it stopped (the file says what is done), after checking the judge and rubric are the same.

What to trust (from calibration, 2026-11-30): faithful and atomic failures, which the judge caught on every seeded
defect; unambiguous and worth only roughly, since the judge is more lenient there than the hand labels.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from doctodeck.costs.ledger import deck_scope
from doctodeck.evals.golden import GOLDEN_DIR, GoldenCase
from doctodeck.evals.judge import PASS_SCORE, RUBRIC_VERSION, Card, CardScore, Criterion, check_independent, judge_cards
from doctodeck.evals.runner import RunFile
from doctodeck.llm.contracts import LlmClient, LlmError
from doctodeck.models import ApiModel
from doctodeck.pipeline.models import GeneratedCard, PipelineOptions

JUDGEMENTS_DIR = GOLDEN_DIR.parent / "judgements"

# Which criteria calibration says the judge can be trusted on. The report marks the others as a rough signal.
TRUSTED = frozenset({Criterion.FAITHFUL, Criterion.ATOMIC})


class JudgeHeader(ApiModel):
    kind: Literal["judge"] = "judge"
    run_id: str
    run_provider: str
    judge_provider: str
    judge_model: str
    rubric_version: str
    started_at: str


class DeckJudgement(ApiModel):
    kind: Literal["deck"] = "deck"
    case_id: str
    status: Literal["ok", "judge_error"]
    scores: list[CardScore] = Field(default_factory=list)  # in card order; empty on a judge error
    error_code: str | None = None
    error_message: str | None = None


class JudgeStop(ApiModel):
    kind: Literal["stopped"] = "stopped"
    case_id: str
    error_code: str
    message: str


class JudgementFileError(Exception):
    pass


@dataclass
class JudgementFile:
    path: Path
    header: JudgeHeader
    decks: dict[str, DeckJudgement] = field(default_factory=dict)
    stopped: JudgeStop | None = None


def judgement_path(run: RunFile, judge_provider: str, folder: Path = JUDGEMENTS_DIR) -> Path:
    return folder / f"{run.header.run_id}.{judge_provider}.jsonl"


def read_judgements(path: Path) -> JudgementFile:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise JudgementFileError(f"{path.name} is empty")
    try:
        result = JudgementFile(path, JudgeHeader.model_validate_json(lines[0]))
        for line in lines[1:]:
            kind = json.loads(line).get("kind")
            if kind == "deck":
                deck = DeckJudgement.model_validate_json(line)
                result.decks[deck.case_id] = deck
                result.stopped = None  # judged past the stop: it was resumed
            elif kind == "stopped":
                result.stopped = JudgeStop.model_validate_json(line)
            else:
                raise JudgementFileError(f"{path.name}: unknown line kind {kind!r}")
    except ValueError as ex:
        raise JudgementFileError(f"{path.name}: {ex}") from ex
    return result


def find_judgements(run: RunFile, folder: Path = JUDGEMENTS_DIR) -> JudgementFile | None:
    """The judgement of `run` under the current rubric, if there is one (the first by judge name if several)."""
    for path in sorted(folder.glob(f"{run.header.run_id}.*.jsonl")) if folder.is_dir() else []:
        found = read_judgements(path)
        if found.header.rubric_version == RUBRIC_VERSION:
            return found
    return None


def _append(path: Path, record: ApiModel) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(record.model_dump_json(by_alias=True) + "\n")


async def judge_run(
    run: RunFile,
    judge: LlmClient,
    cases: dict[str, GoldenCase],
    folder: Path = JUDGEMENTS_DIR,
    options: PipelineOptions | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    progress: Callable[[str], None] = lambda _: None,
) -> JudgementFile:
    """Judge every deck of `run` not judged yet. A judge outage stops here, recorded, ready to resume."""
    options = options or PipelineOptions()
    check_independent(judge, {run.header.provider})
    path = judgement_path(run, judge.provider, folder)
    if path.exists():
        h = read_judgements(path).header
        if (h.judge_model, h.rubric_version) != (judge.model, RUBRIC_VERSION):
            raise JudgementFileError(
                f"{path.name} was judged by {h.judge_model} under rubric {h.rubric_version}; this is {judge.model} "
                f"under {RUBRIC_VERSION}. Move the old file to judge again."
            )
    else:
        folder.mkdir(parents=True, exist_ok=True)
        header = JudgeHeader(
            run_id=run.header.run_id, run_provider=run.header.provider, judge_provider=judge.provider,
            judge_model=judge.model, rubric_version=RUBRIC_VERSION,
            started_at=now().astimezone(UTC).isoformat(timespec="seconds"),
        )  # fmt: skip
        path.write_text(header.model_dump_json(by_alias=True) + "\n", encoding="utf-8", newline="\n")

    done = read_judgements(path).decks
    for case_id in [c for c in run.header.cases if c in run.decks and c not in done]:
        cards = run.decks[case_id].cards
        if case_id not in cases:
            raise JudgementFileError(f"{run.path.name} has case {case_id}, which is no longer in the golden set")
        source = cases[case_id].parse().clean_text.strip()[: options.max_source_chars]
        try:
            with deck_scope(f"judge/{run.header.run_id}/{case_id}"):  # the ledger groups the judge's calls
                judgement = await judge_cards(
                    judge, case_id, source, [Card(i, card.front, card.back) for i, card in enumerate(cards)]
                )
        except LlmError as ex:
            _append(path, JudgeStop(case_id=case_id, error_code=ex.code, message=ex.message))
            progress(f"{case_id}: stopped, {ex.code}: {ex.message}")
            break
        if judgement.ok:
            scores = [judgement.scores[i] for i in range(len(cards))]
            _append(path, DeckJudgement(case_id=case_id, status="ok", scores=scores))
            failing = sum(any(s.score(c) < PASS_SCORE for c in TRUSTED) for s in scores)
            progress(f"{case_id}: {len(scores)} cards judged, {failing} failing faithful or atomic")
        else:
            _append(path, DeckJudgement(case_id=case_id, status="judge_error", error_code=judgement.error_code,
                                        error_message=judgement.error_message))  # fmt: skip
            progress(f"{case_id}: judge error, {judgement.error_code}")
    return read_judgements(path)


# ---------- Summaries ----------


class JudgeSummary(ApiModel):
    judge: str  # "gemini (gemini-2.5-flash)"
    cards: int  # cards with scores
    judge_errors: int  # documents the judge failed on
    fail_rates: dict[Criterion, float | None]  # share of cards scored below PASS_SCORE
    means: dict[Criterion, float | None]


def summarize_judgements(judged: JudgementFile) -> JudgeSummary:
    scores = [s for deck in judged.decks.values() for s in deck.scores]
    n = len(scores)
    return JudgeSummary(
        judge=f"{judged.header.judge_provider} ({judged.header.judge_model})",
        cards=n,
        judge_errors=sum(deck.status == "judge_error" for deck in judged.decks.values()),
        fail_rates={c: (sum(s.score(c) < PASS_SCORE for s in scores) / n if n else None) for c in Criterion},
        means={c: (sum(s.score(c) for s in scores) / n if n else None) for c in Criterion},
    )


@dataclass(frozen=True)
class FailingCard:
    case_id: str
    card: GeneratedCard
    criterion: Criterion
    score: int
    reason: str


def failing_cards(run: RunFile, judged: JudgementFile, criteria=TRUSTED) -> list[FailingCard]:
    """Cards the judge scored below a pass on a trusted criterion, lowest first."""
    found = []
    for case_id, deck in judged.decks.items():
        cards = run.decks[case_id].cards if case_id in run.decks else []
        for score, card in zip(deck.scores, cards, strict=False):
            found += [
                FailingCard(case_id, card, c, score.score(c), score.reason)
                for c in criteria
                if score.score(c) < PASS_SCORE
            ]
    return sorted(found, key=lambda f: f.score)
