"""Judging whole runs (3.3): the judgement file, resuming, the guards, and the report's Judge section, on the fake."""

import asyncio
import json

import pytest

from doctodeck.evals import cli
from doctodeck.evals.golden import load_golden_set
from doctodeck.evals.judge import Criterion, JudgeNotIndependent
from doctodeck.evals.judging import (
    JudgementFileError,
    failing_cards,
    find_judgements,
    judge_run,
    read_judgements,
    summarize_judgements,
)
from doctodeck.evals.report import markdown_report
from doctodeck.evals.runner import EvalSettings, start_eval
from doctodeck.llm.contracts import LlmErrorCode
from doctodeck.llm.fake import FakeLlmClient
from doctodeck.llm.registry import LlmRegistry
from doctodeck.pipeline.prompts import PROMPT_SETS

GOLDEN = load_golden_set()
CASES = {case.id: case for case in GOLDEN}


@pytest.fixture
async def run(tmp_path):
    return await start_eval(GOLDEN[:3], LlmRegistry([FakeLlmClient()]), EvalSettings("fake", PROMPT_SETS["v1"]),
                            tmp_path / "runs")  # fmt: skip


def scores_for(n, **low):
    """A judge answer for n cards: 5 everywhere, except card 0 gets `low`."""
    five = {"faithful": 5, "atomic": 5, "unambiguous": 5, "worth": 5}
    cards = [{"cardId": i, "reason": f"r{i}"} | five | (low if i == 0 else {}) for i in range(n)]
    return json.dumps({"cards": cards})


async def test_every_deck_is_judged_into_its_own_file(run, tmp_path):
    judged = await judge_run(run, FakeLlmClient(), CASES, tmp_path / "j")

    assert judged.path.name == f"{run.header.run_id}.fake.jsonl"
    assert list(judged.decks) == run.header.cases
    for case_id, deck in judged.decks.items():
        assert deck.status == "ok" and len(deck.scores) == len(run.decks[case_id].cards)
    assert read_judgements(judged.path).decks == judged.decks
    summary = summarize_judgements(judged)
    assert summary.fail_rates[Criterion.FAITHFUL] == 1.0  # the fake scores 3 everywhere
    assert summary.cards == sum(len(d.cards) for d in run.decks.values())


async def test_an_outage_stops_and_the_next_call_carries_on(run, tmp_path):
    first = run.header.cases[0]
    fake = FakeLlmClient().returns(scores_for(len(run.decks[first].cards))).fails(LlmErrorCode.RATE_LIMITED)

    stopped = await judge_run(run, fake, CASES, tmp_path / "j")

    assert list(stopped.decks) == [first] and stopped.stopped.case_id == run.header.cases[1]
    again = FakeLlmClient()
    resumed = await judge_run(run, again, CASES, tmp_path / "j")
    assert list(resumed.decks) == run.header.cases and resumed.stopped is None
    assert len(again.requests) == 2  # only the two documents still to do


async def test_a_judge_error_is_recorded_without_scores_and_the_rest_go_on(run, tmp_path):
    judged = await judge_run(run, FakeLlmClient().returns("not json"), CASES, tmp_path / "j")

    first = judged.decks[run.header.cases[0]]
    assert (first.status, first.scores, first.error_code) == ("judge_error", [], LlmErrorCode.INVALID_OUTPUT)
    assert all(d.status == "ok" for d in list(judged.decks.values())[1:])
    assert summarize_judgements(judged).judge_errors == 1


async def test_another_judge_model_cant_continue_a_file(run, tmp_path):
    await judge_run(run, FakeLlmClient(), CASES, tmp_path / "j")
    other = FakeLlmClient()
    other.model = "another-model"

    with pytest.raises(JudgementFileError, match="another-model"):
        await judge_run(run, other, CASES, tmp_path / "j")


async def test_a_real_judge_cant_judge_its_own_providers_run(run, tmp_path):
    fake = FakeLlmClient()
    fake.is_real = True

    with pytest.raises(JudgeNotIndependent):
        await judge_run(run, fake, CASES, tmp_path / "j")


async def test_failing_cards_lists_trusted_criteria_lowest_first(run, tmp_path):
    first = run.header.cases[0]
    n = len(run.decks[first].cards)
    fake = FakeLlmClient().returns(scores_for(n, faithful=1, worth=1))
    for case_id in run.header.cases[1:]:
        fake.returns(scores_for(len(run.decks[case_id].cards)))

    judged = await judge_run(run, fake, CASES, tmp_path / "j")

    failing = failing_cards(run, judged)
    assert [(f.case_id, f.criterion, f.score) for f in failing] == [
        (first, Criterion.FAITHFUL, 1)
    ]  # worth isn't trusted
    assert failing[0].card == run.decks[first].cards[0] and failing[0].reason == "r0"


async def test_the_report_shows_the_judge_only_when_a_run_was_judged(run, tmp_path):
    assert "## Judge" not in markdown_report([run], [None])
    judged = await judge_run(run, FakeLlmClient(), CASES, tmp_path / "j")

    report = markdown_report([run, run], [None, judged])

    assert "## Judge" in report and "| Fails faithful (< 4) | n/a | 100% |" in report
    assert "| Fails worth (< 4), rough |" in report
    assert f"### Failing atomic or faithful in {run.header.run_id}" in report
    assert find_judgements(run, tmp_path / "j").path == judged.path
    assert find_judgements(run, tmp_path / "nowhere") is None


async def test_judge_then_report_from_the_command_line(run, tmp_path, capsys):
    folder = tmp_path / "j"
    args = ["judge", str(run.path), "--judge", "fake", "--judgements-dir", str(folder)]

    assert await asyncio.to_thread(cli.main, args) == 0
    assert "Fails faithful: 100%" in capsys.readouterr().out
    assert cli.main(["report", str(run.path), "--judgements-dir", str(folder)]) == 0
    assert "## Judge" in capsys.readouterr().out
