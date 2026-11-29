"""Every prompt lives here, once, whatever the provider (AnkiX does the same in StructuredLlmClientBase).

The system prompt sets the role and the rules; the user prompt carries the task and the data. The data is
sent as JSON after a marker line, so the model sees clean structure and the fake can read back exactly
what a real model would.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from doctodeck.llm.contracts import LlmRequest
from doctodeck.models import ApiModel
from doctodeck.pipeline.models import CardsOutput, PlanOutput

INPUT_MARKER = "INPUT (JSON):"


class PlanPromptSection(ApiModel):
    index: int
    title: str
    level: int
    words: int
    snippet: str


class PlanPromptInput(ApiModel):
    source_title: str
    word_count: int
    page_count: int
    target_modules: int
    sections: list[PlanPromptSection]


class CardsPromptModule(ApiModel):
    module_index: int
    title: str
    section_titles: list[str]
    section_snippets: list[str]


class CardsPromptInput(ApiModel):
    source_title: str
    target_card_count: int
    modules: list[CardsPromptModule]
    text: str


PLAN_SYSTEM = (
    "You are a curriculum designer for spaced-repetition flashcards. You split learning material into "
    "a few coherent modules, each focused on one learning goal, so a learner is never overloaded. "
    "Answer only with JSON that matches the required schema."
)

CARDS_SYSTEM = """\
You write high-retention flashcards following Piotr Woźniak's 20 Rules of Formulating Knowledge.
1. Minimum information principle: each card tests exactly ONE fact or idea.
2. Front: a precise question of at most 150 characters with a clear retrieval cue. Never put the answer in it.
3. Back: a direct, definitive answer of at most 250 characters.
4. No duplicate, trivial or vague cards.
5. Use only facts from the provided text. Do not invent anything.
Answer only with JSON that matches the required schema."""


def plan_request(data: PlanPromptInput) -> LlmRequest[PlanOutput]:
    prompt = f"""\
Group the outline sections below into about {data.target_modules} thematic modules.
Rules:
1. Every section index belongs to exactly one module. Keep sections in reading order.
2. Group sections that are next to each other and about the same idea.
3. estimatedCards: 3 to 30, based on how much there is to learn in the module.
4. Use only section indices that appear in the input.

{INPUT_MARKER}
{data.model_dump_json(by_alias=True)}"""
    return LlmRequest("plan", PLAN_SYSTEM, prompt, PlanOutput)


def cards_request(data: CardsPromptInput) -> LlmRequest[CardsOutput]:
    prompt = f"""\
Write about {data.target_card_count} flashcards in total from the text below, spread across the modules.
Rules:
1. Set each card's moduleIndex to the module (from the input) whose topic it tests.
2. Prefer the facts that matter most for understanding each module.

{INPUT_MARKER}
{data.model_dump_json(by_alias=True)}"""
    return LlmRequest("cards", CARDS_SYSTEM, prompt, CardsOutput)


def cards_request_v2(data: CardsPromptInput) -> LlmRequest[CardsOutput]:
    """v2 (2026-11-29): the same system prompt and card count as v1; only the user prompt's rules change. Written
    against what v1 missed on Claude Haiku, in general terms rather than the golden set's own facts (that would be
    teaching to the test): v1 spent cards on a second detail of one idea while skipping another idea, dropped one
    side of a comparison or one of two alternatives, and wrote a card about how to run the examples."""
    prompt = f"""\
Write about {data.target_card_count} flashcards in total from the text below, spread across the modules.
Rules:
1. Set each card's moduleIndex to the module (from the input) whose topic it tests.
2. Breadth first: give every distinct key idea in a module one card before giving any idea a second card.
3. When the text contrasts two things (X versus Y), write a card on the difference between them.
4. When the text gives two or more alternatives or mechanisms for the same job, cover each of them.
5. When the text works an example to show an effect, keep the numbers that show it.
6. Skip what isn't the subject itself: how to install or run the examples, notes about the document, credits,
   disclaimers and further reading.

{INPUT_MARKER}
{data.model_dump_json(by_alias=True)}"""
    return LlmRequest("cards", CARDS_SYSTEM, prompt, CardsOutput)


@dataclass(frozen=True)
class PromptSet:
    """One named version of both prompts. The eval runner (3.4) runs the golden set under a version and compares
    versions; the app uses DEFAULT_PROMPTS (v2). To try a change, add a new version: don't edit one in place, or
    old runs stop being comparable (the runner records `fingerprint()` to catch exactly that)."""

    version: str
    plan: Callable[[PlanPromptInput], LlmRequest[PlanOutput]]
    cards: Callable[[CardsPromptInput], LlmRequest[CardsOutput]]

    def fingerprint(self) -> str:
        """A short hash of what this version actually sends, rendered on a fixed sample input. Same version name,
        different fingerprint = someone edited the prompt in place."""
        plan = self.plan(_SAMPLE_PLAN_INPUT)
        cards = self.cards(_SAMPLE_CARDS_INPUT)
        rendered = "\n".join([plan.system_prompt, plan.user_prompt, cards.system_prompt, cards.user_prompt])
        return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]


_SAMPLE_PLAN_INPUT = PlanPromptInput(
    source_title="sample", word_count=100, page_count=1, target_modules=1,
    sections=[PlanPromptSection(index=0, title="S", level=1, words=100, snippet="s")],
)  # fmt: skip
_SAMPLE_CARDS_INPUT = CardsPromptInput(
    source_title="sample", target_card_count=3,
    modules=[CardsPromptModule(module_index=1, title="M", section_titles=["S"], section_snippets=["s"])], text="t",
)  # fmt: skip

PROMPT_SETS: dict[str, PromptSet] = {
    "v1": PromptSet("v1", plan_request, cards_request),
    "v2": PromptSet("v2", plan_request, cards_request_v2),  # cards prompt only
}
# v2 since 2026-11-29: on Claude Haiku, two fresh runs each, fact coverage 85 to 87% (v1) vs 92 to 96% (v2),
# no must-not hits, for about 17% more tokens. v1 stays, so the eval runner can still measure against it.
DEFAULT_PROMPTS = PROMPT_SETS["v2"]


def read_input[T: BaseModel](user_prompt: str, input_type: type[T]) -> T:
    """Read the input JSON back out of a prompt. Used by the fake."""
    _, marker, data = user_prompt.partition(INPUT_MARKER)
    if not marker:
        raise ValueError("The prompt has no input block.")
    return input_type.model_validate_json(data)
