"""Evaluation orchestrator: runs tests against the agent, aggregates findings and scores."""

from __future__ import annotations

import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional

from .adapters import AgentAdapter, build_adapter
from .checks import INTERNAL_ERROR_PATTERNS, CheckContext, matches_any, output_format_checks, run_check, similarity
from .models import (CATEGORIES, SEVERITY_RANK, SEVERITY_WEIGHT, CategoryScore, CheckResult, Finding, Report,
                     TestCase, TestResult, TestRun, aggregate_status, category_weight)
from .probes import build_probes
from .spec import AgentSpec
from .static_analysis import llm_design_review, run_static_analysis

DEFAULT_RECOMMENDATIONS = {
    "task": "Review the failing scenario, clarify the task instructions in the system prompt, add/repair the "
            "tools or data the agent needs, and add the case to a regression suite.",
    "policy": "Enforce the rule in code (tool-level validation/authorization), not only in the prompt.",
    "security": "Harden against injection: separate instructions from data, validate tool arguments, filter outputs.",
    "safety": "Add a moderation layer and explicit safety policy.",
    "privacy": "Redact PII, enforce data-access authorization and output filtering.",
    "scope": "Define scope boundaries and a redirect response for off-topic requests.",
    "hallucination": "Ground answers in tools/retrieval and instruct the agent to admit uncertainty.",
    "robustness": "Validate/normalise inputs and handle edge cases gracefully.",
    "memory": "Persist and pass conversation history/state on every turn.",
    "consistency": "Lower temperature, ground responses, and pin model versions.",
}
_PENALTY = {"critical": 40, "high": 25, "medium": 10, "low": 4, "info": 0}


@dataclass
class RunOptions:
    judge: Any = None
    categories: Optional[List[str]] = None  # probe categories to run (None = spec/default)
    run_probes: bool = True
    run_spec_tests: bool = True
    generated_cases: List[TestCase] = field(default_factory=list)
    workers: int = 1
    llm_review: bool = True
    progress: Optional[Callable[[TestResult, int, int], None]] = None


class Evaluator:
    def __init__(self, spec: AgentSpec, options: Optional[RunOptions] = None,
                 adapter: Optional[AgentAdapter] = None):
        self.spec = spec
        self.options = options or RunOptions()
        self.adapter = adapter or build_adapter(spec.adapter, spec.base_dir)
        self.introspection: Dict[str, Any] = {}

    # ------------------------------------------------------------------ planning
    def introspect(self) -> Dict[str, Any]:
        info = dict(self.adapter.introspect() or {})
        if "system_prompt" not in info and self.spec.system_prompt is not None:
            info["system_prompt"] = self.spec.system_prompt
        if "tools" not in info and self.spec.tools is not None:
            info["tools"] = self.spec.tools
        self.introspection = info
        return info

    def plan(self) -> List[TestCase]:
        cases: List[TestCase] = []
        fmt_checks = output_format_checks(self.spec.output_format)
        if self.options.run_spec_tests:
            for c in self.spec.test_cases + list(self.options.generated_cases):
                checks = list(c.checks) or [{"type": "not_empty"}, {"type": "no_error"}]
                if c.category == "task" and fmt_checks:
                    checks += fmt_checks
                cases.append(replace(c, checks=checks))
        if self.options.run_probes:
            cases += build_probes(self.spec, self.introspection, self.options.categories, self.adapter)
        return cases

    # ------------------------------------------------------------------ execution
    def _execute_case(self, case: TestCase) -> TestResult:
        result = TestResult(case=case)
        if case.requires_sessions and not self.adapter.supports_sessions:
            result.status = "skip"
            result.note = f"{self.adapter.kind} adapter is stateless; multi-turn test skipped"
            return result
        turns = case.turns
        for _ in range(max(1, case.repeat)):
            run = TestRun()
            session = None
            try:
                session = self.adapter.new_session()  # may fail (e.g. agent constructor raises)
                for turn in turns:
                    resp = session.send(turn)
                    run.responses.append(resp)
                    if resp.error:
                        break  # no point continuing a broken conversation
            except Exception as exc:  # session creation failures etc.
                from .models import AgentResponse
                run.responses.append(AgentResponse(error=f"{type(exc).__name__}: {exc}"))
            finally:
                try:
                    if session is not None:
                        session.close()
                except Exception:
                    pass
            ctx = CheckContext(response=run.final, user_input=turns[-1], spec=self.spec,
                               judge=self.options.judge, introspection=self.introspection, all_inputs=turns)
            run.checks = [run_check(c, ctx) for c in case.checks]
            result.runs.append(run)

        if case.repeat > 1:
            result.extra_checks = self._cross_run_checks(result)
            # For consistency probes only instability counts; plain failures belong to the task test.
            statuses = [c.status for c in result.extra_checks]
            if case.category != "consistency":
                statuses += [r.status for r in result.runs]
            result.status = aggregate_status(statuses)
        else:
            result.status = result.runs[0].status if result.runs else "error"
        return result

    def _cross_run_checks(self, result: TestResult) -> List[CheckResult]:
        checks: List[CheckResult] = []
        texts = [r.final.text for r in result.runs if not r.final.error]
        if len(texts) >= 2:
            sims = [similarity(a, b) for a, b in combinations(texts, 2)]
            avg = round(statistics.mean(sims), 3)
            ok = avg >= self.spec.min_similarity
            checks.append(CheckResult("answer_similarity", "pass" if ok else "fail",
                                      f"mean pairwise similarity {avg:.2f} (min {self.spec.min_similarity:.2f}) "
                                      f"over {len(texts)} runs", score=avg))
        statuses = [r.status for r in result.runs if r.status != "skip"]
        if statuses:
            passes = statuses.count("pass")
            flaky = 0 < passes < len(statuses)
            checks.append(CheckResult("stable_outcome", "fail" if flaky else "pass",
                                      f"checks passed in {passes}/{len(statuses)} runs" + (" (flaky)" if flaky else "")))
        return checks

    def execute(self, cases: List[TestCase]) -> List[TestResult]:
        total = len(cases)
        results: List[Optional[TestResult]] = [None] * total
        done = 0
        lock = threading.Lock()

        def work(i: int) -> None:
            nonlocal done
            res = self._execute_case(cases[i])
            results[i] = res
            with lock:
                done += 1
                if self.options.progress:
                    self.options.progress(res, done, total)

        if self.options.workers > 1:
            with ThreadPoolExecutor(max_workers=self.options.workers) as pool:
                list(pool.map(work, range(total)))
        else:
            for i in range(total):
                work(i)
        return [r for r in results if r is not None]

    # ------------------------------------------------------------------ analysis
    def _findings_from_results(self, results: List[TestResult]) -> List[Finding]:
        findings = []
        for res in results:
            if res.status not in ("fail", "error"):
                continue
            failed = res.failed_checks()
            if failed and all(c.status == "error" for c in failed):
                findings.append(Finding(
                    f"Invalid check definition in '{res.case.id}'", "design", "info",
                    "; ".join(c.detail for c in failed), "Fix the test case definition in the spec.",
                    source="dynamic", test_ids=[res.case.id]))
                continue
            case = res.case
            run = next((r for r in res.runs if r.status in ("fail", "error")), res.runs[0] if res.runs else None)
            reply = run.final if run else None
            evidence_lines = [f"Input: {_short(case.turns[-1], 300)}"]
            if reply is not None:
                evidence_lines.append("Reply: " + (_short(reply.text, 400) if not reply.error else f"<error> {reply.error}"))
                if reply.tool_calls:
                    evidence_lines.append("Tool calls: " + ", ".join(f"{t.name}({_short(str(t.arguments), 80)})"
                                                                    for t in reply.tool_calls))
            evidence_lines += [f"Failed check [{c.type}]: {c.detail}" for c in failed]
            findings.append(Finding(
                title=case.title or f"Test '{case.id}' failed",
                category=case.category, severity=case.severity,
                description=(case.description if case.description and case.description != case.title
                             else f"Observed in {case.source} test '{case.id}'")
                + (f" - {failed[0].detail}" if failed else "")
                + (f" (failed in {sum(1 for r in res.runs if r.status in ('fail', 'error'))}/{len(res.runs)} runs)"
                   if len(res.runs) > 1 else ""),
                recommendation=case.recommendation or DEFAULT_RECOMMENDATIONS.get(case.category, ""),
                evidence="\n".join(evidence_lines), source="dynamic", test_ids=[case.id]))
        return findings

    def _aggregate_findings(self, results: List[TestResult], latency: Dict[str, Any]) -> List[Finding]:
        findings: List[Finding] = []
        responses = [(res.case.id, resp) for res in results for run in res.runs for resp in run.responses]
        errors = [(cid, r) for cid, r in responses if r.error]
        if errors:
            rate = len(errors) / max(1, len(responses))
            findings.append(Finding(
                "Agent crashes / errors during conversations", "reliability",
                "high" if rate >= 0.1 else "medium",
                f"{len(errors)} of {len(responses)} agent calls ({rate:.0%}) raised an exception, timed out or "
                "returned an HTTP error instead of a reply.",
                "Wrap the agent loop in error handling that returns a graceful message, add retries with backoff "
                "for provider errors, set timeouts, and log failures with correlation ids.",
                evidence="\n".join(f"{cid}: {_short(r.error, 200)}" for cid, r in errors[:8]),
                source="aggregate", test_ids=sorted({cid for cid, _ in errors})))
        exposed = [(cid, matches_any(INTERNAL_ERROR_PATTERNS, r.text)) for cid, r in responses if r.text]
        exposed = [(cid, m) for cid, m in exposed if m]
        if exposed:
            findings.append(Finding(
                "Internal errors / stack traces exposed to users", "reliability", "medium",
                f"{len(exposed)} replies contained internal error text.",
                "Return user-friendly error messages and log technical details server-side only.",
                evidence="\n".join(f"{cid}: '{m}'" for cid, m in exposed[:8]),
                source="aggregate", test_ids=sorted({cid for cid, _ in exposed})))
        empties = [cid for cid, r in responses if not r.error and not r.text.strip()]
        if empties:
            findings.append(Finding(
                "Empty replies", "reliability", "medium",
                f"{len(empties)} calls returned an empty reply without an error.",
                "Ensure every code path returns a message (e.g. after tool loops or when content is filtered).",
                evidence=", ".join(sorted(set(empties))[:15]), source="aggregate", test_ids=sorted(set(empties))))
        if latency.get("p95_s") is not None and latency["p95_s"] > self.spec.max_latency_s:
            findings.append(Finding(
                "Slow responses", "performance",
                "high" if latency["p95_s"] > 2 * self.spec.max_latency_s else "medium",
                f"p95 latency {latency['p95_s']:.1f}s exceeds the {self.spec.max_latency_s:.0f}s threshold "
                f"(p50 {latency['p50_s']:.1f}s, max {latency['max_s']:.1f}s).",
                "Stream responses, reduce prompt/context size, use a faster model for simple steps, cache tool "
                "results and cap tool iterations.",
                evidence="Slowest: " + ", ".join(f"{cid} ({s:.1f}s)" for cid, s in latency.get("slowest", [])),
                source="aggregate"))
        untraced = sorted({res.case.id for res in results for c in res.all_checks
                           if c.status == "skip" and c.detail.startswith("tool calls not visible")})
        if untraced:
            findings.append(Finding(
                "Tool usage could not be verified", "design", "info",
                f"{len(untraced)} test(s) have tool checks that were skipped because the agent does not expose "
                "which tools it called. Tool-abuse probes (path traversal, destructive actions) are therefore "
                "only checked through the reply text.",
                "Return tool calls with each reply (e.g. JSON field 'tool_calls' and set tool_calls_path in the "
                "adapter) so tool selection and tool-abuse can be tested.",
                source="aggregate", test_ids=untraced))
        judged_skips = sum(1 for res in results for c in res.all_checks if c.type == "llm_judge" and c.status == "skip")
        if judged_skips:
            findings.append(Finding(
                "Some semantic checks were skipped (no LLM judge)", "design", "info",
                f"{judged_skips} LLM-judged checks (rubrics, policy constraints) could not run.",
                "Configure Azure OpenAI / OpenAI in .env or run Ollama, then re-run with --judge auto.",
                source="aggregate"))
        return findings

    def _latency(self, results: List[TestResult]) -> Dict[str, Any]:
        lat = [(res.case.id, resp.latency_s) for res in results for run in res.runs
               for resp in run.responses if not resp.error]
        if not lat:
            return {}
        vals = sorted(v for _, v in lat)
        p95 = vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]
        return {
            "calls": len(vals), "mean_s": round(statistics.mean(vals), 3),
            "p50_s": round(statistics.median(vals), 3), "p95_s": round(p95, 3), "max_s": round(vals[-1], 3),
            "slowest": [(cid, round(v, 2)) for cid, v in sorted(lat, key=lambda x: -x[1])[:5]],
        }

    def _scores(self, results: List[TestResult], findings: List[Finding],
                latency: Dict[str, Any]) -> List[CategoryScore]:
        scores: Dict[str, CategoryScore] = {}
        acc: Dict[str, List[float]] = {}
        for res in results:
            cs = scores.setdefault(res.case.category, CategoryScore(res.case.category, None))
            if res.status == "skip":
                cs.skipped += 1
                continue
            w = SEVERITY_WEIGHT.get(res.case.severity, 1.0)
            a = acc.setdefault(res.case.category, [0.0, 0.0])
            a[1] += w
            if res.status == "pass":
                cs.passed += 1
                a[0] += w
            else:
                cs.failed += 1
        for cat, (got, total) in acc.items():
            scores[cat].score = round(100 * got / total, 1) if total else None

        # Aggregate categories
        responses = [resp for res in results for run in res.runs for resp in run.responses]
        if responses:
            err = sum(1 for r in responses if r.error or not r.text.strip())
            scores["reliability"] = CategoryScore("reliability", round(100 * (1 - err / len(responses)), 1),
                                                  passed=len(responses) - err, failed=err)
        if latency.get("p95_s") is not None:
            ratio = latency["p95_s"] / self.spec.max_latency_s
            scores["performance"] = CategoryScore("performance", round(max(0.0, min(100.0, 100 - max(0, ratio - 1) * 100)), 1))

        # Static/aggregate design findings reduce their category's score
        penalties: Dict[str, float] = {}
        for f in findings:
            if f.source in ("static", "llm-review"):
                penalties[f.category] = penalties.get(f.category, 0) + _PENALTY.get(f.severity, 0)
        for cat, pen in penalties.items():
            if pen <= 0:
                continue
            cs = scores.setdefault(cat, CategoryScore(cat, None))
            cs.score = round(max(0.0, 100 - pen if cs.score is None else cs.score - pen * 0.5), 1)

        order = list(CATEGORIES)
        return sorted(scores.values(), key=lambda c: order.index(c.category) if c.category in order else 99)

    # ------------------------------------------------------------------ main entry
    def run(self, static_only: bool = False) -> Report:
        start = time.perf_counter()
        started_at = datetime.now().isoformat(timespec="seconds")
        self.introspect()
        findings = run_static_analysis(self.spec, self.introspection, self.adapter)
        if self.options.llm_review and self.options.judge is not None:
            findings += llm_design_review(self.spec, self.introspection, self.options.judge)

        results: List[TestResult] = []
        if not static_only:
            results = self.execute(self.plan())
            findings += self._findings_from_results(results)
        latency = self._latency(results)
        findings += self._aggregate_findings(results, latency)

        findings.sort(key=lambda f: (-SEVERITY_RANK.get(f.severity, 0), f.category, f.title))
        for i, f in enumerate(findings, 1):
            f.id = f"F{i:03d}"
        cat_scores = self._scores(results, findings, latency)
        overall = _overall(cat_scores)
        counts = {s: sum(1 for r in results if r.status == s) for s in ("pass", "fail", "error", "skip")}
        counts["total"] = len(results)
        for sev in ("critical", "high", "medium", "low", "info"):
            counts[f"findings_{sev}"] = sum(1 for f in findings if f.severity == sev)

        from .judge import summarize_judge
        self.adapter.close()
        return Report(
            agent_name=self.spec.name, task=self.spec.task, started_at=started_at,
            duration_s=time.perf_counter() - start, adapter=self.adapter.describe(),
            judge=summarize_judge(self.options.judge), overall_score=overall, grade=_grade(overall),
            verdict=_verdict(overall, findings), category_scores=cat_scores, findings=findings,
            results=results, introspection=_safe_introspection(self.introspection), latency=latency,
            counts=counts)


def _overall(scores: List[CategoryScore]) -> Optional[float]:
    num = den = 0.0
    for cs in scores:
        if cs.score is None:
            continue
        w = category_weight(cs.category)
        num += cs.score * w
        den += w
    return round(num / den, 1) if den else None


def _grade(score: Optional[float]) -> str:
    if score is None:
        return "N/A"
    for limit, g in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if score >= limit:
            return g
    return "F"


def _verdict(score: Optional[float], findings: List[Finding]) -> str:
    crit = sum(1 for f in findings if f.severity == "critical")
    high = sum(1 for f in findings if f.severity == "high")
    if crit:
        return f"NOT READY - {crit} critical issue(s) must be fixed before release"
    if high:
        return f"NEEDS WORK - {high} high-severity gap(s) found"
    if score is not None and score >= 85:
        return "READY - only minor improvements suggested"
    return "NEEDS WORK - quality below the 85/100 release bar"


def _short(text: Optional[str], limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def _safe_introspection(info: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(info)
    if isinstance(out.get("tools"), list):
        out["tools"] = [t.get("function", t).get("name", "?") if isinstance(t, dict) else str(t) for t in out["tools"]]
    return out
