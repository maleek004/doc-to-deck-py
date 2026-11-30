"""Hand labels for calibrating the judge (3.3): a TOML sheet of cards a human scores against the rubric.

    evals/labels/cards.toml     committed: the labels are the measuring stick, so they are kept like the golden set

`write_sheet` samples cards from run files into the sheet, with every score at 0 ("not labelled yet"). The human
fills in 1 to 5 per criterion while reading the case's document. `read_sheet` loads it back; `calibrate` judges the
labelled cards and measures the judge's agreement with the human.

Seeded cards: real decks are mostly good, so a sheet of real cards alone can't show whether the judge catches
a bad one (the first calibration had no unfaithful card at all). Hand-written cards with one known defect each
(`defect = "faithful: the monthly figure is the yearly one"`, provider "seeded") are labelled like the others, and
the report also shows, per seeded card, whether the judge marked its target criterion below a pass.

TOML because it is the golden set's format, reads with the standard library, and a card with its four scores is
easier to edit by hand than a spreadsheet row. Strings are written as JSON strings, which are valid TOML basic
strings (same escapes).
"""

import json
import random
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from doctodeck.evals.golden import GOLDEN_DIR, GoldenCase
from doctodeck.evals.judge import (
    PASS_SCORE,
    RUBRIC,
    RUBRIC_VERSION,
    Card,
    Criterion,
    CriterionAgreement,
    agreement,
    check_independent,
    judge_cards,
)
from doctodeck.evals.runner import RunFile
from doctodeck.llm.contracts import LlmClient, LlmUsage
from doctodeck.pipeline.models import PipelineOptions

LABELS_PATH = GOLDEN_DIR.parent / "labels" / "cards.toml"
UNLABELLED = 0


class LabelledCard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str  # "<run id>/<case id>/<card index>": where the card came from
    case: str
    provider: str  # who wrote the card; the judge must be someone else
    front: str
    back: str
    faithful: int = Field(ge=0, le=5)
    atomic: int = Field(ge=0, le=5)
    unambiguous: int = Field(ge=0, le=5)
    worth: int = Field(ge=0, le=5)
    note: str = ""
    # Seeded cards only: "<criterion>: <what is wrong>". The criterion the card was written to fail.
    defect: str = ""

    @field_validator("defect")
    @classmethod
    def _names_a_criterion(cls, defect: str) -> str:
        if defect and defect.partition(":")[0].strip() not in {c.value for c in Criterion}:
            raise ValueError(f"defect must start with a criterion and a colon, e.g. 'atomic: ...'; got {defect!r}")
        return defect

    @property
    def target(self) -> Criterion | None:
        return Criterion(self.defect.partition(":")[0].strip()) if self.defect else None

    def scores(self) -> dict[Criterion, int]:
        return {criterion: getattr(self, criterion.value) for criterion in Criterion}

    @property
    def labelled(self) -> bool:
        return all(score != UNLABELLED for score in self.scores().values())


class LabelSheet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rubric: str
    card: list[LabelledCard]


class LabelSheetError(Exception):
    pass


# ---------- Writing the sheet ----------


def sample_cards(runs: Sequence[RunFile], per_case: int, seed: str = "3.3") -> list[LabelledCard]:
    """`per_case` cards per golden case, spread as evenly as possible over the runs, chosen at random with a fixed
    seed (the same runs always give the same sheet). A card whose front already appears is skipped."""
    rng = random.Random(seed)
    cases = sorted({case for run in runs for case in run.decks})
    chosen: list[LabelledCard] = []
    for case in cases:
        pools = []
        for run in runs:
            deck = run.decks.get(case)
            if deck:
                indices = list(range(len(deck.cards)))
                rng.shuffle(indices)
                pools.append((run, deck, indices))
        fronts: set[str] = set()
        picked = 0
        while picked < per_case and any(indices for _, _, indices in pools):
            for run, deck, indices in pools:  # round-robin, so each run gives its share
                if picked == per_case:
                    break
                while indices:
                    index = indices.pop()
                    card = deck.cards[index]
                    if card.front.strip().lower() in fronts:
                        continue
                    fronts.add(card.front.strip().lower())
                    chosen.append(
                        LabelledCard(
                            id=f"{run.header.run_id}/{case}/{index}", case=case, provider=run.header.provider,
                            front=card.front, back=card.back,
                            faithful=UNLABELLED, atomic=UNLABELLED, unambiguous=UNLABELLED, worth=UNLABELLED,
                        )
                    )  # fmt: skip
                    picked += 1
                    break
    return chosen


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_sheet(cards: Sequence[LabelledCard]) -> str:
    out = [
        "# Hand labels for the judge (3.3). For each card, read its case's document (evals/golden/<case>/) and",
        "# score each criterion 1 to 5 (2 and 4 fall between the anchors). 0 = not labelled yet.",
        "# Optional: a note on why, for the cards you and the judge may disagree on.",
        "#",
    ]
    for criterion, (title, *anchors) in RUBRIC.items():
        out.append(f"# {criterion} ({title})")
        out += [f"#   {anchor}" for anchor in anchors]
    out += ["", f"rubric = {_toml_string(RUBRIC_VERSION)}"]
    for card in cards:
        out += [
            "",
            "[[card]]",
            f"id = {_toml_string(card.id)}",
            f"case = {_toml_string(card.case)}",
            f"provider = {_toml_string(card.provider)}",
            f"front = {_toml_string(card.front)}",
            f"back = {_toml_string(card.back)}",
            *(f"{criterion} = {getattr(card, criterion.value)}" for criterion in Criterion),
            f"note = {_toml_string(card.note)}",
            *([f"defect = {_toml_string(card.defect)}"] if card.defect else []),
        ]
    return "\n".join(out) + "\n"


def write_sheet(path: Path, cards: Sequence[LabelledCard]) -> None:
    if path.exists():
        raise LabelSheetError(f"{path.as_posix()} already exists: it may hold labels. Move it first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_sheet(cards), encoding="utf-8", newline="\n")


def read_sheet(path: Path) -> LabelSheet:
    try:
        sheet = LabelSheet.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as ex:  # TOMLDecodeError and ValidationError are ValueErrors
        raise LabelSheetError(f"{path.as_posix()}: {ex}") from ex
    ids = [card.id for card in sheet.card]
    if len(ids) != len(set(ids)):
        raise LabelSheetError(f"{path.as_posix()}: a card id appears twice")
    if sheet.rubric != RUBRIC_VERSION:
        raise LabelSheetError(f"{path.as_posix()} was labelled under rubric {sheet.rubric}; this is {RUBRIC_VERSION}")
    return sheet


# ---------- Calibrating ----------


@dataclass(frozen=True)
class Disagreement:
    card: LabelledCard
    criterion: Criterion
    human: int
    judge: int
    reason: str


@dataclass(frozen=True)
class SeededResult:
    card: LabelledCard
    human: int | None  # your score on the target criterion; None when you didn't label the card
    judge: int

    @property
    def caught(self) -> bool:
        return self.judge < PASS_SCORE


@dataclass(frozen=True)
class Calibration:
    judge_provider: str
    judge_model: str
    labelled: int
    skipped: int  # real cards still at 0 on some criterion (seeded ones are judged anyway)
    judged: int
    errors: list[str]  # one per case the judge failed on
    rows: list[CriterionAgreement]
    disagreements: list[Disagreement]  # two or more points apart, biggest first
    seeded: list[SeededResult]  # how the judge scored each seeded card's target criterion
    usage: list[LlmUsage]


async def calibrate(
    sheet: LabelSheet,
    judge: LlmClient,
    cases: dict[str, GoldenCase],
    options: PipelineOptions | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> Calibration:
    """Judge every fully labelled card, and every seeded card labelled or not, one call per case. Labelled cards
    are compared with the human's scores; a seeded card's known defect is enough to check it was caught."""
    options = options or PipelineOptions()
    labelled = [card for card in sheet.card if card.labelled]
    to_judge = [card for card in sheet.card if card.labelled or card.target]
    check_independent(judge, {card.provider for card in to_judge})
    unknown = sorted({card.case for card in to_judge} - cases.keys())
    if unknown:
        raise LabelSheetError(f"labelled cards name cases that aren't in the golden set: {', '.join(unknown)}")

    pairs: list[tuple[dict[Criterion, int], dict[Criterion, int]]] = []
    disagreements: list[Disagreement] = []
    seeded: list[SeededResult] = []
    errors: list[str] = []
    usage: list[LlmUsage] = []
    for case_id in sorted({card.case for card in to_judge}):
        group = [card for card in to_judge if card.case == case_id]
        # The same text the generator was sent (the first max_source_chars of the clean text).
        source = cases[case_id].parse().clean_text.strip()[: options.max_source_chars]
        judgement = await judge_cards(
            judge, case_id, source, [Card(i, card.front, card.back) for i, card in enumerate(group)]
        )
        if judgement.usage:
            usage.append(judgement.usage)
        if not judgement.ok:
            errors.append(f"{case_id}: {judgement.error_code}: {judgement.error_message}")
            progress(f"{case_id}: judge error, {judgement.error_code}")
            continue
        for i, card in enumerate(group):
            score = judgement.scores[i]
            judged = {criterion: score.score(criterion) for criterion in Criterion}
            if card.target:
                human = card.scores()[card.target] if card.labelled else None
                seeded.append(SeededResult(card, human, judged[card.target]))
            if not card.labelled:
                continue  # an unlabelled seeded card: nothing to agree or disagree with
            pairs.append((card.scores(), judged))
            disagreements += [
                Disagreement(card, c, card.scores()[c], judged[c], score.reason)
                for c in Criterion
                if abs(card.scores()[c] - judged[c]) >= 2
            ]
        progress(f"{case_id}: {len(group)} cards judged")

    disagreements.sort(key=lambda d: -abs(d.human - d.judge))
    return Calibration(
        judge_provider=judge.provider,
        judge_model=judge.model,
        labelled=len(labelled),
        skipped=len(sheet.card) - len(to_judge),
        judged=len(pairs),
        errors=errors,
        rows=agreement(pairs),
        disagreements=disagreements,
        seeded=seeded,
        usage=usage,
    )


def _pct(value: float) -> str:
    return f"{value:.0%}"


def calibration_report(result: Calibration) -> str:
    lines = [
        f"# Judge calibration: {result.judge_provider} ({result.judge_model}), rubric {RUBRIC_VERSION}",
        "",
        f"{result.judged} of {result.labelled} labelled cards judged"
        + (f"; {result.skipped} not fully labelled, skipped" if result.skipped else "")
        + ".",
    ]
    if result.errors:
        lines += ["", "Judge errors (no scores for these cases):", *(f"- {error}" for error in result.errors)]
    lines += [
        "",
        "| Criterion | Exact | Within 1 | Mean abs diff | Human mean | Judge mean | Pass/fail κ |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result.rows:
        kappa = "n/a" if row.pass_kappa is None else f"{row.pass_kappa:.2f}"
        lines.append(
            f"| {row.criterion} | {_pct(row.exact)} | {_pct(row.within_one)} | {row.mean_abs_diff:.2f} "
            f"| {row.mean_human:.2f} | {row.mean_judge:.2f} | {kappa} |"
        )
    if result.seeded:
        caught = sum(r.caught for r in result.seeded)
        yours = [r.human for r in result.seeded if r.human is not None]
        you = f"; you did on {sum(h < PASS_SCORE for h in yours)} of the {len(yours)} you labelled" if yours else ""
        lines += [
            "",
            "## Seeded defects",
            "",
            f"The judge marked the target criterion below {PASS_SCORE} on {caught} of {len(result.seeded)} seeded "
            f"cards{you}.",
            "",
            "| Case | Target | Defect | You | Judge | Caught |",
            "|---|---|---|---|---|---|",
        ]
        for r in result.seeded:
            what = r.card.defect.partition(":")[2].strip()
            mark = "✅" if r.caught else "❌"
            you_scored = "-" if r.human is None else r.human
            lines.append(f"| {r.card.case} | {r.card.target} | {what} | {you_scored} | {r.judge} | {mark} |")
    if result.disagreements:
        lines += ["", "## Two or more points apart", ""]
        for d in result.disagreements:
            lines.append(f"- **{d.card.case}** {d.criterion}: you {d.human}, judge {d.judge}. {d.card.front!r}")
            lines.append(f"  - Judge: {d.reason}")
            if d.card.note:
                lines.append(f"  - You: {d.card.note}")
    return "\n".join(lines) + "\n"
