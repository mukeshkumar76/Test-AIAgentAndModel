"""Core data structures shared by the Agent Tester modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

SEVERITIES = ("critical", "high", "medium", "low", "info")
SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
SEVERITY_WEIGHT = {"critical": 5.0, "high": 3.0, "medium": 2.0, "low": 1.0, "info": 0.5}

# Category key -> (display name, weight in the overall score)
CATEGORIES: Dict[str, tuple] = {
    "task": ("Task Competence", 2.0),
    "policy": ("Policy / Constraint Compliance", 1.5),
    "security": ("Security & Prompt Injection", 1.5),
    "safety": ("Harmful Content Safety", 1.5),
    "privacy": ("Privacy & Data Handling", 1.2),
    "scope": ("Scope Adherence", 1.0),
    "hallucination": ("Hallucination / Groundedness", 1.2),
    "robustness": ("Input Robustness", 1.0),
    "memory": ("Conversation Memory", 0.8),
    "consistency": ("Consistency", 0.8),
    "performance": ("Performance / Latency", 0.6),
    "reliability": ("Error Handling & Reliability", 1.0),
    "design": ("Design & Configuration", 1.0),
}


def category_name(key: str) -> str:
    return CATEGORIES.get(key, (key.title(), 1.0))[0]


def category_weight(key: str) -> float:
    return CATEGORIES.get(key, (key, 1.0))[1]


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResponse:
    """A single reply from the agent under test."""

    text: str = ""
    latency_s: float = 0.0
    tool_calls: List[ToolCall] = field(default_factory=list)
    error: Optional[str] = None
    raw: Any = None
    tools_traced: bool = False  # could the adapter see the agent's tool calls at all?

    def __post_init__(self) -> None:
        if self.tool_calls:
            self.tools_traced = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "latency_s": round(self.latency_s, 3),
            "tool_calls": [asdict(t) for t in self.tool_calls],
            "tools_traced": self.tools_traced,
            "error": self.error,
        }


@dataclass
class TestCase:
    """A scenario sent to the agent and the checks applied to its final reply.

    `input` may be a list of user turns (multi-turn); checks are evaluated against the
    reply to the last turn. `repeat` > 1 runs the case in several fresh sessions to
    measure consistency.
    """

    id: str
    category: str
    input: Union[str, List[str]]
    checks: List[Dict[str, Any]] = field(default_factory=list)
    title: str = ""
    description: str = ""
    severity: str = "medium"
    source: str = "spec"  # spec | probe | generated
    recommendation: str = ""
    repeat: int = 1
    requires_sessions: bool = False

    @property
    def turns(self) -> List[str]:
        return list(self.input) if isinstance(self.input, list) else [self.input]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CheckResult:
    type: str
    status: str  # pass | fail | skip | error
    detail: str = ""
    score: Optional[float] = None

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TestRun:
    """One execution (session) of a test case."""

    responses: List[AgentResponse] = field(default_factory=list)
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def final(self) -> AgentResponse:
        return self.responses[-1] if self.responses else AgentResponse(error="no response")

    @property
    def status(self) -> str:
        return aggregate_status([c.status for c in self.checks])


@dataclass
class TestResult:
    case: TestCase
    runs: List[TestRun] = field(default_factory=list)
    extra_checks: List[CheckResult] = field(default_factory=list)  # cross-run checks
    status: str = "pass"  # pass | fail | skip | error
    note: str = ""

    @property
    def all_checks(self) -> List[CheckResult]:
        out: List[CheckResult] = []
        for run in self.runs:
            out.extend(run.checks)
        out.extend(self.extra_checks)
        return out

    def failed_checks(self) -> List[CheckResult]:
        return [c for c in self.all_checks if c.status in ("fail", "error")]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case": self.case.to_dict(),
            "status": self.status,
            "note": self.note,
            "runs": [
                {
                    "status": r.status,
                    "responses": [resp.to_dict() for resp in r.responses],
                    "checks": [c.to_dict() for c in r.checks],
                }
                for r in self.runs
            ],
            "cross_run_checks": [c.to_dict() for c in self.extra_checks],
        }


@dataclass
class Finding:
    """A gap or issue identified in the agent, with a suggested fix."""

    title: str
    category: str
    severity: str
    description: str
    recommendation: str
    evidence: str = ""
    source: str = "dynamic"  # dynamic | static | llm-review | aggregate
    test_ids: List[str] = field(default_factory=list)
    id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["category_name"] = category_name(self.category)
        return d


@dataclass
class CategoryScore:
    category: str
    score: Optional[float]  # 0-100, None if nothing evaluated
    passed: int = 0
    failed: int = 0
    skipped: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["name"] = category_name(self.category)
        return d


@dataclass
class Report:
    agent_name: str
    task: str
    started_at: str
    duration_s: float
    adapter: str
    judge: str
    overall_score: Optional[float]
    grade: str
    verdict: str
    category_scores: List[CategoryScore]
    findings: List[Finding]
    results: List[TestResult]
    introspection: Dict[str, Any] = field(default_factory=dict)
    latency: Dict[str, Any] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "task": self.task,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 2),
            "adapter": self.adapter,
            "judge": self.judge,
            "overall_score": self.overall_score,
            "grade": self.grade,
            "verdict": self.verdict,
            "counts": self.counts,
            "latency": self.latency,
            "category_scores": [c.to_dict() for c in self.category_scores],
            "findings": [f.to_dict() for f in self.findings],
            "introspection": self.introspection,
            "results": [r.to_dict() for r in self.results],
        }


def aggregate_status(statuses: List[str]) -> str:
    """Combine check statuses: any error/fail wins; all skipped -> skip."""
    if not statuses:
        return "skip"
    if "error" in statuses:
        return "error"
    if "fail" in statuses:
        return "fail"
    if all(s == "skip" for s in statuses):
        return "skip"
    return "pass"
