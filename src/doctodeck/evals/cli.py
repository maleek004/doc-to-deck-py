"""`doctodeck-eval`: run the golden set, resume a stopped run, and report on runs.

    uv run doctodeck-eval run --provider fake               # the app's prompt version (v2)
    uv run doctodeck-eval run --provider gemini --prompt v1         # real calls, through the response cache
    uv run doctodeck-eval run --resume evals/runs/<id>.jsonl         # after a rate limit, carry on
    uv run doctodeck-eval report evals/runs/<a>.jsonl evals/runs/<b>.jsonl --out evals/report.md
    uv run doctodeck-eval label-sheet evals/runs/<a>.jsonl evals/runs/<b>.jsonl   # cards to label by hand
    uv run doctodeck-eval calibrate --judge gemini        # the judge vs your labels (evals/labels/cards.toml)
    uv run doctodeck-eval judge evals/runs/<id>.jsonl --judge gemini     # judge a whole run; `report` shows it

Keys come from the environment or `.env` in the current folder, like the app. Real providers always run behind
the response cache (LLM_CACHE, or data/llm-cache.sqlite3 when unset) unless --no-cache: a rerun of an unchanged
prompt then costs nothing, and quota goes only to what changed.
"""

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from doctodeck.costs.guardrails import Guardrails
from doctodeck.costs.ledger import Ledger
from doctodeck.costs.prices import PRICES
from doctodeck.evals.golden import GOLDEN_DIR, load_golden_set
from doctodeck.evals.judge import JudgeNotIndependent
from doctodeck.evals.judging import (
    JUDGEMENTS_DIR,
    JudgementFileError,
    find_judgements,
    judge_run,
    summarize_judgements,
)
from doctodeck.evals.labels import (
    LABELS_PATH,
    LabelSheetError,
    calibrate,
    calibration_report,
    read_sheet,
    sample_cards,
    write_sheet,
)
from doctodeck.evals.report import markdown_report
from doctodeck.evals.runner import EvalSettings, RunFile, RunFileError, read_run, resume_eval, start_eval
from doctodeck.llm.cache import ResponseCache
from doctodeck.llm.contracts import LlmError
from doctodeck.llm.registry import build_registry
from doctodeck.pipeline.prompts import DEFAULT_PROMPTS, PROMPT_SETS

RUNS_DIR = GOLDEN_DIR.parent / "runs"
DEFAULT_CACHE = Path("data/llm-cache.sqlite3")
EXIT_INCOMPLETE = 2  # the run stopped on a provider outage: resume it later


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doctodeck-eval", description="Evaluate deck generation on the golden set.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the golden set (or resume a stopped run)")
    run.add_argument("--provider", default="fake", help="fake, gemini or claude (default: fake)")
    run.add_argument(
        "--prompt",
        default=DEFAULT_PROMPTS.version,
        choices=sorted(PROMPT_SETS),
        help=f"prompt version (default: {DEFAULT_PROMPTS.version}, the app's)",
    )
    run.add_argument("--cases", help="comma-separated case ids (default: all)")
    run.add_argument("--resume", type=Path, metavar="RUN_FILE", help="carry on a stopped run")
    run.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help=argparse.SUPPRESS)
    run.add_argument("--no-cache", action="store_true", help="call real providers even for repeat requests")

    report = commands.add_parser("report", help="Markdown report of one or more run files")
    report.add_argument("runs", nargs="+", type=Path, metavar="RUN_FILE")
    report.add_argument("--out", type=Path, help="write the report here instead of printing it")
    report.add_argument("--judgements-dir", type=Path, default=JUDGEMENTS_DIR, help=argparse.SUPPRESS)

    sheet = commands.add_parser("label-sheet", help="sample cards from run files into a sheet to label by hand")
    sheet.add_argument("runs", nargs="+", type=Path, metavar="RUN_FILE")
    sheet.add_argument("--per-case", type=int, default=6, help="cards per golden case (default: 6)")
    sheet.add_argument("--out", type=Path, default=LABELS_PATH, help=f"default: {_rel(LABELS_PATH)}")

    cal = commands.add_parser("calibrate", help="judge the hand-labelled cards and measure agreement")
    cal.add_argument("--judge", required=True, help="the judging provider; must differ from the cards' generator")
    cal.add_argument("--labels", type=Path, default=LABELS_PATH, help=f"default: {_rel(LABELS_PATH)}")
    cal.add_argument("--out", type=Path, help="also write the report here")
    cal.add_argument("--no-cache", action="store_true", help="call the judge even for a repeat request")

    jdg = commands.add_parser("judge", help="judge every deck of a run file (resumes if judged before)")
    jdg.add_argument("run", type=Path, metavar="RUN_FILE")
    jdg.add_argument("--judge", required=True, help="the judging provider; must differ from the run's provider")
    jdg.add_argument("--no-cache", action="store_true", help="call the judge even for a repeat request")
    jdg.add_argument("--judgements-dir", type=Path, default=JUDGEMENTS_DIR, help=argparse.SUPPRESS)
    return parser


def _rel(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_env() -> None:
    """`.env` into the environment without overriding what is already set (uvicorn's loader does the same)."""
    if Path(".env").is_file():
        from dotenv import load_dotenv  # installed with uvicorn[standard]

        load_dotenv(".env", override=False)


def _cache() -> ResponseCache:
    return ResponseCache(os.environ.get("LLM_CACHE", "").strip() or DEFAULT_CACHE)


async def _run(args: argparse.Namespace) -> int:
    cases = load_golden_set()
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        unknown = sorted(set(wanted) - {case.id for case in cases})
        if unknown:
            print(f"Unknown case(s): {', '.join(unknown)}", file=sys.stderr)
            return 1
        cases = [case for case in cases if case.id in wanted]

    prompts = PROMPT_SETS[args.prompt]
    provider = args.provider
    if args.resume:  # the run file decides what this run is
        header = read_run(args.resume).header
        provider, prompts = header.provider, PROMPT_SETS.get(header.prompt_version, prompts)

    cache = None if args.no_cache else _cache()
    async with httpx.AsyncClient() as http:
        # Eval calls cost money too: recorded in the ledger, and under the same daily cap as the app.
        llms = build_registry(http, cache, Ledger.from_env(), Guardrails.from_env())
        try:
            # Only real clients are wrapped in the cache (registry.py): a fake run is never "cached".
            cached = cache is not None and llms.get(provider).is_real
            today = datetime.now(UTC).date()
            settings = EvalSettings(provider=provider, prompts=prompts, cached=cached, prices=PRICES.prices_on(today))
            if args.resume:
                run = await resume_eval(args.resume, cases, llms, settings, progress=print)
            else:
                run = await start_eval(cases, llms, settings, args.runs_dir, progress=print)
        finally:
            await llms.aclose()
    return _finish(run)


def _finish(run: RunFile) -> int:
    print()
    print(markdown_report([run]))
    print(f"Run file: {run.path.as_posix()}")
    if not run.complete:
        print(
            f"Incomplete ({len(run.missing)} case(s) left). Resume: doctodeck-eval run --resume {run.path.as_posix()}"
        )
        return EXIT_INCOMPLETE
    return 0


def _report(args: argparse.Namespace) -> int:
    runs = [read_run(path) for path in args.runs]
    text = markdown_report(runs, [find_judgements(run, args.judgements_dir) for run in runs])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {args.out.as_posix()}")
    else:
        print(text)
    return 0


def _label_sheet(args: argparse.Namespace) -> int:
    cards = sample_cards([read_run(path) for path in args.runs], args.per_case)
    write_sheet(args.out, cards)
    print(f"Wrote {len(cards)} cards to {_rel(args.out)}. Score each 1 to 5, then: doctodeck-eval calibrate --judge X")
    return 0


async def _calibrate(args: argparse.Namespace) -> int:
    sheet = read_sheet(args.labels)
    cases = {case.id: case for case in load_golden_set()}
    cache = None if args.no_cache else _cache()
    async with httpx.AsyncClient() as http:
        llms = build_registry(http, cache, Ledger.from_env(), Guardrails.from_env())
        try:
            result = await calibrate(sheet, llms.get(args.judge), cases, progress=print)
        finally:
            await llms.aclose()
    text = calibration_report(result)
    print()
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {_rel(args.out)}")
    return 0 if result.judged else 1


async def _judge(args: argparse.Namespace) -> int:
    run = read_run(args.run)
    cases = {case.id: case for case in load_golden_set()}
    cache = None if args.no_cache else _cache()
    async with httpx.AsyncClient() as http:
        llms = build_registry(http, cache, Ledger.from_env(), Guardrails.from_env())
        try:
            judged = await judge_run(run, llms.get(args.judge), cases, args.judgements_dir, progress=print)
        finally:
            await llms.aclose()
    summary = summarize_judgements(judged)
    print()
    for criterion, rate in summary.fail_rates.items():
        print(f"Fails {criterion}: {'n/a' if rate is None else f'{rate:.0%}'}")
    print(f"Judgement file: {_rel(judged.path)}. See it with: doctodeck-eval report {_rel(run.path)}")
    if judged.stopped:
        print(f"Stopped at {judged.stopped.case_id}. Run the same command again to carry on.")
        return EXIT_INCOMPLETE
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _load_env()
    # Windows consoles default to a legacy code page; the report has ✅ and ⚠️ in it.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.command == "run":
            return asyncio.run(_run(args))
        if args.command == "calibrate":
            return asyncio.run(_calibrate(args))
        if args.command == "judge":
            return asyncio.run(_judge(args))
        return _label_sheet(args) if args.command == "label-sheet" else _report(args)
    # LlmError here: e.g. an unknown provider, before anything ran
    except (RunFileError, LlmError, LabelSheetError, JudgeNotIndependent, JudgementFileError) as ex:
        print(f"Error: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
