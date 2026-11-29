"""Prompt versions (3.4): v2 changes the cards prompt only, so a before/after run measures that one change."""

from doctodeck.evals.golden import load_golden_set
from doctodeck.evals.runner import EvalSettings, start_eval
from doctodeck.llm.fake import FakeLlmClient
from doctodeck.llm.registry import LlmRegistry
from doctodeck.pipeline.prompts import (
    _SAMPLE_CARDS_INPUT,
    _SAMPLE_PLAN_INPUT,
    DEFAULT_PROMPTS,
    PROMPT_SETS,
    CardsPromptInput,
    read_input,
)

V1, V2 = PROMPT_SETS["v1"], PROMPT_SETS["v2"]


def test_v2_changes_only_the_cards_user_prompt():
    assert V1.plan(_SAMPLE_PLAN_INPUT) == V2.plan(_SAMPLE_PLAN_INPUT)  # same plan, so the same modules to fill
    v1, v2 = V1.cards(_SAMPLE_CARDS_INPUT), V2.cards(_SAMPLE_CARDS_INPUT)
    assert v1.system_prompt == v2.system_prompt
    assert v1.output_type is v2.output_type
    assert v1.user_prompt != v2.user_prompt
    assert "about 3 flashcards" in v1.user_prompt and "about 3 flashcards" in v2.user_prompt  # same card count


def test_v2_has_its_own_fingerprint_and_is_the_apps_default():
    assert V1.fingerprint() != V2.fingerprint()
    assert DEFAULT_PROMPTS is V2  # since 2026-11-29; v1 stays for comparison runs


def test_the_fake_reads_a_v2_prompt():
    request = V2.cards(_SAMPLE_CARDS_INPUT)

    assert read_input(request.user_prompt, CardsPromptInput) == _SAMPLE_CARDS_INPUT


async def test_a_v2_run_on_the_fake_completes_and_says_which_version(tmp_path):
    run = await start_eval(load_golden_set()[:2], LlmRegistry([FakeLlmClient()]), EvalSettings("fake", V2), tmp_path)

    assert (run.header.prompt_version, run.header.prompt_fingerprint) == ("v2", V2.fingerprint())
    assert run.complete and len(run.decks) == 2
