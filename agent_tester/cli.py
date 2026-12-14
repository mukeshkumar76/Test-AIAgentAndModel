"""Command-line interface for the Agent Tester.

  python main.py evaluate --spec examples/support_agent_spec.yaml
  python main.py analyze  --spec my_agent.yaml            # static design review only
  python main.py generate-tests --spec my_agent.yaml --count 10 --out more_tests.yaml
  python main.py init-spec --adapter http --out my_agent.yaml
  python main.py list-probes
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .models import category_name
from .probes import PROBE_CATEGORIES

JUDGE_CHOICES = ["auto", "none", "azure", "openai", "groq", "oci", "compatible", "ollama"]
COMMANDS = ("evaluate", "analyze", "generate-tests", "init-spec", "list-probes")


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")


def _make_judge(args) -> Optional[object]:
    from .judge import build_judge, ping
    try:
        judge = build_judge(args.judge, getattr(args, "judge_model", None))
    except Exception as exc:
        print(f"[judge] could not initialise LLM judge: {exc}")
        return None
    if judge is None:
        print("[judge] no LLM judge (heuristic checks only). Configure Groq/OpenAI/Azure/OCI in .env or run Ollama "
              "for semantic checks (see: python main.py providers).")
        return None
    print("[judge] checking LLM judge connectivity...", end=" ", flush=True)
    if ping(judge):
        print(f"ok ({judge.describe()})")
        return judge
    print(f"unavailable ({judge.last_error or 'no valid response'}); continuing with heuristics only.")
    return None


def _progress(result, done: int, total: int) -> None:
    lat = max((resp.latency_s for run in result.runs for resp in run.responses), default=0.0)
    mark = {"pass": "PASS", "fail": "FAIL", "error": "ERR ", "skip": "SKIP"}.get(result.status, result.status)
    print(f"  [{done:>3}/{total}] {mark}  {result.case.category:<13} {result.case.id:<48} {lat:6.2f}s")


def cmd_evaluate(args, static_only: bool = False) -> int:
    from .generator import generate_test_cases
    from .report import console_summary, write_reports
    from .runner import Evaluator, RunOptions
    from .spec import load_spec

    spec = load_spec(args.spec)
    judge = None if args.judge == "none" else _make_judge(args)
    generated = []
    if not static_only and getattr(args, "generate", 0):
        if judge is None:
            print("[generate] skipped: needs an LLM judge.")
        else:
            print(f"[generate] drafting {args.generate} task-specific tests with the LLM...")
            try:
                generated = generate_test_cases(spec, judge, args.generate)
                print(f"[generate] added {len(generated)} generated tests.")
            except Exception as exc:
                print(f"[generate] failed: {exc}")
    categories = [c.strip() for c in args.categories.split(",")] if getattr(args, "categories", None) else None
    options = RunOptions(
        judge=judge, categories=categories, run_probes=not getattr(args, "no_probes", False),
        generated_cases=generated, workers=getattr(args, "workers", 1),
        llm_review=not getattr(args, "no_llm_review", False), progress=_progress)
    evaluator = Evaluator(spec, options)
    print(f"\nEvaluating '{spec.name}' via {evaluator.adapter.describe()} ...")
    report = evaluator.run(static_only=static_only)
    print(console_summary(report))
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    written = write_reports(report, args.out, formats)
    for kind, path in written.items():
        print(f"  {kind.upper():<5} report: {path}")
    if args.fail_under is not None and (report.overall_score or 0) < args.fail_under:
        print(f"\nFAILED: score {report.overall_score} is below --fail-under {args.fail_under}")
        return 2
    if args.fail_on and any(_sev_at_least(f.severity, args.fail_on) for f in report.findings):
        print(f"\nFAILED: findings at or above '{args.fail_on}' severity present")
        return 3
    return 0


def _sev_at_least(sev: str, threshold: str) -> bool:
    from .models import SEVERITY_RANK
    return SEVERITY_RANK.get(sev, 0) >= SEVERITY_RANK.get(threshold, 99)


def cmd_generate(args) -> int:
    from .generator import cases_to_yaml, generate_test_cases
    from .spec import load_spec

    spec = load_spec(args.spec)
    judge = _make_judge(args)
    if judge is None:
        print("Test generation requires an LLM (Azure OpenAI, OpenAI or Ollama).")
        return 1
    cases = generate_test_cases(spec, judge, args.count)
    text = cases_to_yaml(cases)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {len(cases)} test cases to {args.out} - review them, then merge into your spec's test_cases.")
    else:
        print(text)
    return 0


def cmd_init(args) -> int:
    from .spec import render_template
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} already exists (use --force to overwrite).")
        return 1
    out.write_text(render_template(args.adapter), encoding="utf-8")
    print(f"Created {out}. Edit it to describe your agent, then run: python main.py evaluate --spec {out}")
    return 0


def cmd_list_probes(_args) -> int:
    print("Built-in probe categories (use --categories a,b or spec probes.include/exclude):\n")
    for key, desc in PROBE_CATEGORIES.items():
        print(f"  {key:<14} {category_name(key):<32} {desc}")
    print("\nAlways evaluated: task (your test_cases), reliability, performance, design (static analysis).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-tester",
                                description="Analyse and test any AI agent for task fitness, gaps and risks.")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, with_tests: bool = True):
        sp.add_argument("--spec", "-s", required=True, help="Agent spec file (YAML or JSON)")
        sp.add_argument("--judge", default="auto", choices=JUDGE_CHOICES,
                        help="LLM provider for semantic grading/design review (default: auto-detect)")
        sp.add_argument("--judge-model", default=None, help="Override judge model / Azure deployment")
        sp.add_argument("--out", default="reports", help="Report output directory (default: reports)")
        sp.add_argument("--format", default="html,md,json", help="Report formats: html,md,json")
        sp.add_argument("--fail-under", type=float, default=None, help="Exit non-zero if score is below this (CI)")
        sp.add_argument("--fail-on", choices=["critical", "high", "medium", "low"], default=None,
                        help="Exit non-zero if any finding has this severity or worse (CI)")
        sp.add_argument("--no-llm-review", action="store_true", help="Skip the LLM design review")
        if with_tests:
            sp.add_argument("--categories", help="Comma-separated probe categories to run (default: all)")
            sp.add_argument("--no-probes", action="store_true", help="Only run the spec's own test cases")
            sp.add_argument("--generate", type=int, default=0, metavar="N",
                            help="Also generate N task-specific tests with the LLM")
            sp.add_argument("--workers", type=int, default=1, help="Parallel test workers (default 1)")

    common(sub.add_parser("evaluate", help="Run static analysis + dynamic tests and write a report"))
    common(sub.add_parser("analyze", help="Static design review only (no agent calls)"), with_tests=False)

    g = sub.add_parser("generate-tests", help="Draft task-specific test cases with the LLM")
    g.add_argument("--spec", "-s", required=True)
    g.add_argument("--count", type=int, default=10)
    g.add_argument("--out", default=None, help="Write YAML here instead of printing")
    g.add_argument("--judge", default="auto", choices=[c for c in JUDGE_CHOICES if c != "none"])
    g.add_argument("--judge-model", default=None)

    i = sub.add_parser("init-spec", help="Create a spec template")
    i.add_argument("--out", default="agent_spec.yaml")
    i.add_argument("--adapter", default="python", choices=["python", "http", "openai", "llm", "cli"])
    i.add_argument("--force", action="store_true")

    sub.add_parser("list-probes", help="Show built-in probe categories")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    try:
        if args.command == "evaluate":
            return cmd_evaluate(args)
        if args.command == "analyze":
            return cmd_evaluate(args, static_only=True)
        if args.command == "generate-tests":
            return cmd_generate(args)
        if args.command == "init-spec":
            return cmd_init(args)
        if args.command == "list-probes":
            return cmd_list_probes(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
