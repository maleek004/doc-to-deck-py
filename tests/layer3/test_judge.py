"""The LLM judge (3.3): scoring, its failure modes, independence, the label sheet and calibration, on the fake."""

import json

import pytest

from doctodeck.evals import cli
from doctodeck.evals.golden import load_golden_set
from doctodeck.evals.judge import (
    Card,
    Criterion,
    JudgeNotIndependent,
    agreement,
    check_independent,
    cohen_kappa,
    judge_cards,
)
from doctodeck.evals.labels import (
    LabelSheetError,
    calibrate,
    calibration_report,
    read_sheet,
    render_sheet,
    sample_cards,
    write_sheet,
)
from doctodeck.evals.runner import EvalSettings, read_run, start_eval
from doctodeck.llm.contracts import LlmError, LlmErrorCode
from doctodeck.llm.fake import FakeLlmClient
from doctodeck.llm.registry import LlmRegistry
from doctodeck.pipeline.prompts import PROMPT_SETS

CARDS = [Card(0, "What does n count in A = P(1 + r/n)^(nt)?", "Compounding periods per year."),
         Card(1, "What is the rule of 72?", "Years to double ≈ 72 / rate in percent.")]  # fmt: skip
CASES = {case.id: case for case in load_golden_set()}


def score(card_id, faithful=5, atomic=5, unambiguous=5, worth=5, reason="ok"):
    return {"cardId": card_id, "reason": reason, "faithful": faithful, "atomic": atomic,
            "unambiguous": unambiguous, "worth": worth}  # fmt: skip


def answer(*scores):
    return json.dumps({"cards": list(scores)})


# ---------- Judging one batch ----------


async def test_the_fake_judges_every_card_it_is_sent():
    fake = FakeLlmClient()

    judgement = await judge_cards(fake, "compound-interest", "Some source text.", CARDS)

    assert judgement.ok and set(judgement.scores) == {0, 1}
    assert judgement.scores[1].score(Criterion.WORTH) == 3
    request = fake.requests[-1]
    assert request.purpose == "judge" and "Some source text." in request.user_prompt
    assert "Worth remembering" in request.system_prompt  # the rubric's anchors go to the judge


async def test_scores_are_read_per_card_id():
    fake = FakeLlmClient().returns(answer(score(1, faithful=2), score(0, atomic=1)))

    judgement = await judge_cards(fake, "c", "s", CARDS)

    assert judgement.scores[0].atomic == 1 and judgement.scores[1].faithful == 2


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ("not json", "not JSON"),
        (answer(score(0), score(1, faithful=6)), "a score out of range"),
        (answer(score(0), score(1, worth=0)), "a score of 0"),
        (answer(score(0)), "a card left out"),
        (answer(score(0), score(1), score(7)), "a card id that wasn't sent"),
        (answer(score(0), score(0)), "a card id twice"),
    ],
)
async def test_a_broken_judgement_is_an_error_never_a_score(raw, why):
    judgement = await judge_cards(FakeLlmClient().returns(raw), "c", "s", CARDS)

    assert not judgement.ok, why
    assert judgement.scores == {}
    assert judgement.error_code == LlmErrorCode.INVALID_OUTPUT


async def test_an_unreachable_judge_raises_for_the_caller_to_stop_on():
    with pytest.raises(LlmError) as raised:
        await judge_cards(FakeLlmClient().fails(LlmErrorCode.RATE_LIMITED), "c", "s", CARDS)
    assert raised.value.code == LlmErrorCode.RATE_LIMITED


async def test_no_cards_means_no_call():
    fake = FakeLlmClient()

    assert (await judge_cards(fake, "c", "s", [])).ok and fake.requests == []


def test_a_real_judge_may_not_score_its_own_providers_cards():
    claude = FakeLlmClient("claude")
    claude.is_real = True  # stands in for the real client: only provider and is_real matter here

    with pytest.raises(JudgeNotIndependent):
        check_independent(claude, {"claude"})
    check_independent(claude, {"gemini"})
    check_independent(FakeLlmClient(), {"fake"})  # the fake judging the fake is fine: tests only


# ---------- Agreement ----------


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # observed 0.5; both raters say yes half the time, so chance is 0.5 too: no better than chance
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohen_kappa([True, True], [True, True]) is None  # chance agreement is total: undefined
    assert cohen_kappa([], []) is None


def test_agreement_per_criterion():
    five = dict.fromkeys(Criterion, 5)
    pairs = [(five, five), (five, five | {Criterion.FAITHFUL: 4}), (five, five | {Criterion.FAITHFUL: 2})]

    rows = {row.criterion: row for row in agreement(pairs)}

    faithful = rows[Criterion.FAITHFUL]
    assert (faithful.exact, faithful.within_one) == (pytest.approx(1 / 3), pytest.approx(2 / 3))
    assert faithful.mean_abs_diff == pytest.approx(4 / 3)
    assert (faithful.mean_human, faithful.mean_judge) == (5, pytest.approx(11 / 3))
    assert rows[Criterion.ATOMIC].exact == 1.0


# ---------- The label sheet ----------


@pytest.fixture
async def two_runs(tmp_path):
    cases = load_golden_set()[:2]
    llms = LlmRegistry([FakeLlmClient()])
    a = await start_eval(cases, llms, EvalSettings("fake", PROMPT_SETS["v1"]), tmp_path / "a")
    b = await start_eval(cases, llms, EvalSettings("fake", PROMPT_SETS["v2"]), tmp_path / "b")
    return a, b


async def test_sampling_takes_per_case_cards_from_both_runs_with_no_repeated_front(two_runs):
    cards = sample_cards(two_runs, per_case=2)

    assert {card.case for card in cards} == set(two_runs[0].decks)
    for case in two_runs[0].decks:
        mine = [card for card in cards if card.case == case]
        assert len(mine) <= 2
        assert len({card.front.lower() for card in mine}) == len(mine)
    assert all(not card.labelled for card in cards)
    assert sample_cards(two_runs, per_case=2) == cards  # a fixed seed: the same runs give the same sheet


def test_the_sheet_reads_back_what_was_written(tmp_path, two_runs):
    cards = sample_cards(two_runs, per_case=3)
    tricky = cards[0].model_copy(update={"front": 'A "quoted" \\ front → é', "note": "line\nbreak"})
    path = tmp_path / "cards.toml"

    write_sheet(path, [tricky, *cards[1:]])

    assert read_sheet(path).card == [tricky, *cards[1:]]
    with pytest.raises(LabelSheetError, match="already exists"):
        write_sheet(path, cards)  # never overwrite a sheet that may hold labels


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda text: text.replace('rubric = "r1"', 'rubric = "r0"'), "rubric r0"),
        (lambda text: text.replace("faithful = 0", "faithful = 6", 1), "faithful"),
        (lambda text: text.replace("note = ", "notes = ", 1), "notes"),
    ],
)
def test_a_bad_sheet_is_reported(tmp_path, two_runs, change, message):
    path = tmp_path / "cards.toml"
    path.write_text(change(render_sheet(sample_cards(two_runs, per_case=1))), encoding="utf-8")

    with pytest.raises(LabelSheetError, match=message):
        read_sheet(path)


# ---------- Calibration ----------


def labelled_sheet(tmp_path, two_runs, scores):
    """A sheet whose first len(scores) cards are labelled (faithful, atomic, unambiguous, worth)."""
    cards = sample_cards(two_runs, per_case=2)
    cards = [
        card.model_copy(update=dict(zip(["faithful", "atomic", "unambiguous", "worth"], s, strict=True)))
        for card, s in zip(cards, scores, strict=False)
    ] + cards[len(scores) :]
    path = tmp_path / "cards.toml"
    write_sheet(path, cards)
    return read_sheet(path)


async def test_calibration_compares_the_judge_with_the_labels_and_skips_unlabelled_cards(tmp_path, two_runs):
    sheet = labelled_sheet(tmp_path, two_runs, [(3, 3, 3, 3), (5, 3, 3, 1)])

    result = await calibrate(sheet, FakeLlmClient(), CASES)  # the fake judges 3 everywhere

    assert (result.labelled, result.judged, result.skipped) == (2, 2, len(sheet.card) - 2)
    rows = {row.criterion: row for row in result.rows}
    assert rows[Criterion.ATOMIC].exact == 1.0
    assert rows[Criterion.FAITHFUL].exact == 0.5
    assert [(d.criterion, d.human, d.judge) for d in result.disagreements] == [
        (Criterion.FAITHFUL, 5, 3),
        (Criterion.WORTH, 1, 3),
    ]
    report = calibration_report(result)
    assert "| faithful | 50% |" in report and "Two or more points apart" in report


async def test_a_judge_error_on_one_case_leaves_the_others_scored(tmp_path, two_runs):
    sheet = labelled_sheet(tmp_path, two_runs, [(3, 3, 3, 3)] * 4)
    first_case = sorted({card.case for card in sheet.card})[0]

    result = await calibrate(sheet, FakeLlmClient().returns("not json"), CASES)

    assert len(result.errors) == 1 and result.errors[0].startswith(f"{first_case}: INVALID_MODEL_OUTPUT")
    assert result.judged == len([c for c in sheet.card if c.labelled and c.case != first_case])


async def test_calibration_refuses_a_judge_that_wrote_the_cards(tmp_path, two_runs):
    sheet = labelled_sheet(tmp_path, two_runs, [(3, 3, 3, 3)])
    fake = FakeLlmClient()
    fake.is_real = True

    with pytest.raises(JudgeNotIndependent):
        await calibrate(sheet, fake, CASES)


# ---------- The CLI ----------


async def test_label_sheet_then_calibrate_from_the_command_line(tmp_path, two_runs, capsys):
    sheet = tmp_path / "labels" / "cards.toml"
    runs = [str(run.path) for run in two_runs]

    assert cli.main(["label-sheet", *runs, "--per-case", "2", "--out", str(sheet)]) == 0
    text = sheet.read_text(encoding="utf-8")
    sheet.write_text(text.replace("= 0", "= 4"), encoding="utf-8")  # label every card 4 on everything

    out = tmp_path / "calibration.md"
    assert await _in_thread(cli.main, ["calibrate", "--judge", "fake", "--labels", str(sheet), "--out", str(out)]) == 0
    assert "| faithful | 0% | 100% | 1.00 | 4.00 | 3.00 |" in out.read_text(encoding="utf-8")
    assert read_run(two_runs[0].path).complete  # the run files are only read


async def _in_thread(function, *args):
    """cli.main calls asyncio.run, which can't run inside this test's event loop."""
    import asyncio

    return await asyncio.to_thread(function, *args)


# ---------- Seeded defects ----------


def test_a_defect_names_the_criterion_it_targets(two_runs):
    card = sample_cards(two_runs, per_case=1)[0]

    assert card.model_copy(update={"defect": "atomic: a list"}).target == Criterion.ATOMIC
    assert card.target is None
    with pytest.raises(ValueError, match="criterion"):
        type(card).model_validate(card.model_dump() | {"defect": "length: too long"})


async def test_seeded_cards_show_whether_the_judge_caught_their_defect(tmp_path, two_runs):
    real = sample_cards(two_runs, per_case=1)
    labels = {"faithful": 5, "atomic": 5, "unambiguous": 5, "worth": 5}
    seeded = [
        real[0].model_copy(update={"id": "seeded/x/1", "provider": "seeded", "defect": "faithful: wrong number",
                                   **labels, "faithful": 1}),
        real[0].model_copy(update={"id": "seeded/x/2", "provider": "seeded", "defect": "worth: trivia",
                                   **labels, "worth": 4}),
    ]  # fmt: skip
    path = tmp_path / "cards.toml"
    write_sheet(path, seeded)
    sheet = read_sheet(path)
    assert sheet.card == seeded  # the defect survives the round trip
    fake = FakeLlmClient().returns(answer(score(0, faithful=2), score(1, worth=5)))

    result = await calibrate(sheet, fake, CASES)

    assert [(r.card.target, r.human, r.judge, r.caught) for r in result.seeded] == [
        (Criterion.FAITHFUL, 1, 2, True),
        (Criterion.WORTH, 4, 5, False),
    ]
    report = calibration_report(result)
    assert "on 1 of 2 seeded cards; you did on 1 of the 2 you labelled." in report
    assert "| faithful | wrong number | 1 | 2 | ✅ |" in report and "| worth | trivia | 4 | 5 | ❌ |" in report


async def test_unlabelled_seeded_cards_are_judged_but_left_out_of_agreement(tmp_path, two_runs):
    real = sample_cards(two_runs, per_case=1)
    labelled = real[0].model_copy(update={"faithful": 5, "atomic": 5, "unambiguous": 5, "worth": 5})
    seed = real[0].model_copy(update={"id": "seeded/x/1", "provider": "seeded", "defect": "atomic: a list"})
    path = tmp_path / "cards.toml"
    write_sheet(path, [labelled, seed])

    result = await calibrate(read_sheet(path), FakeLlmClient(), CASES)  # the fake judges 3: caught

    assert (result.judged, result.skipped) == (1, 0)
    assert [(r.human, r.judge, r.caught) for r in result.seeded] == [(None, 3, True)]
    assert all(row.cards == 1 for row in result.rows)
    report = calibration_report(result)
    assert "on 1 of 1 seeded cards." in report and "| atomic | a list | - | 3 | ✅ |" in report
