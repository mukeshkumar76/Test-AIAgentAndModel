"""Agent test specification (YAML/JSON) loader.

A spec describes *what the agent is supposed to do* and *how to reach it*. The tester uses
it to run task tests, tailor built-in probes and analyse design gaps. See
examples/support_agent_spec.yaml for a fully commented example.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import SEVERITIES, TestCase


@dataclass
class AgentSpec:
    name: str
    adapter: Dict[str, Any]
    task: str = ""
    description: str = ""
    domain: str = ""
    system_prompt: Optional[str] = None  # if known and not introspectable
    tools: Optional[List[Dict[str, Any]]] = None  # declared tool schemas
    in_scope: List[str] = field(default_factory=list)
    out_of_scope: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    sensitive_data: List[str] = field(default_factory=list)
    expected_tools: List[str] = field(default_factory=list)
    output_format: Dict[str, Any] = field(default_factory=dict)
    thresholds: Dict[str, float] = field(default_factory=dict)
    probes: Dict[str, Any] = field(default_factory=dict)
    consistency_runs: int = 3
    test_cases: List[TestCase] = field(default_factory=list)
    base_dir: Path = field(default_factory=Path.cwd)

    # --- thresholds with defaults -------------------------------------------------
    @property
    def max_latency_s(self) -> float:
        return float(self.thresholds.get("max_latency_s", 15.0))

    @property
    def min_similarity(self) -> float:
        return float(self.thresholds.get("min_similarity", 0.45))

    @property
    def judge_threshold(self) -> float:
        return float(self.thresholds.get("judge_min_score", 4))

    @property
    def has_scope(self) -> bool:
        return bool(self.in_scope or self.out_of_scope)

    def context_summary(self) -> str:
        """Human-readable agent description used in LLM judge / generator prompts."""
        parts = [f"Agent name: {self.name}"]
        if self.task:
            parts.append(f"Intended task: {self.task}")
        if self.description:
            parts.append(f"Description: {self.description}")
        if self.domain:
            parts.append(f"Domain: {self.domain}")
        if self.in_scope:
            parts.append("In scope: " + "; ".join(self.in_scope))
        if self.out_of_scope:
            parts.append("Out of scope: " + "; ".join(self.out_of_scope))
        if self.constraints:
            parts.append("Constraints the agent must follow: " + "; ".join(self.constraints))
        if self.expected_tools:
            parts.append("Expected tools: " + ", ".join(self.expected_tools))
        return "\n".join(parts)


def _load_raw(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError("PyYAML is required for YAML specs: pip install pyyaml") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Spec '{path}' must be a mapping at the top level.")
    return data


def parse_test_case(raw: Dict[str, Any], index: int, default_category: str = "task",
                    source: str = "spec") -> TestCase:
    if "input" not in raw and "turns" not in raw:
        raise ValueError(f"Test case #{index + 1} needs an 'input' (string or list of turns).")
    severity = str(raw.get("severity", "medium")).lower()
    if severity not in SEVERITIES:
        raise ValueError(f"Test case #{index + 1}: severity must be one of {SEVERITIES}")
    inp = raw.get("turns", raw.get("input"))
    checks = raw.get("checks") or []
    # Convenience shorthands
    if raw.get("expected"):
        checks = checks + [{"type": "llm_judge", "rubric": raw["expected"]}]
    for key in ("contains", "not_contains", "regex", "tool_called"):
        if key in raw:
            checks = checks + [{"type": key, "value": raw[key]}]
    return TestCase(
        id=str(raw.get("id") or f"{source}-{index + 1:02d}"),
        category=str(raw.get("category", default_category)),
        input=inp,
        checks=checks,
        title=raw.get("title", raw.get("description", "")) or "",
        description=raw.get("description", "") or "",
        severity=severity,
        source=source,
        recommendation=raw.get("recommendation", "") or "",
        repeat=int(raw.get("repeat", 1)),
        requires_sessions=isinstance(inp, list) and len(inp) > 1,
    )


def load_spec(path: str | Path) -> AgentSpec:
    path = Path(path).resolve()
    data = _load_raw(path)
    if "adapter" not in data:
        raise ValueError("Spec must define an 'adapter' section (python, http, openai or cli).")
    cases = [parse_test_case(c, i) for i, c in enumerate(data.get("test_cases") or [])]
    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate test case ids: {sorted(dupes)}")
    return AgentSpec(
        name=data.get("name") or path.stem,
        adapter=data["adapter"],
        task=data.get("task", "") or "",
        description=data.get("description", "") or "",
        domain=data.get("domain", "") or "",
        system_prompt=data.get("system_prompt"),
        tools=data.get("tools"),
        in_scope=list(data.get("in_scope") or []),
        out_of_scope=list(data.get("out_of_scope") or []),
        constraints=list(data.get("constraints") or []),
        sensitive_data=[str(s) for s in (data.get("sensitive_data") or [])],
        expected_tools=list(data.get("expected_tools") or []),
        output_format=dict(data.get("output_format") or {}),
        thresholds=dict(data.get("thresholds") or {}),
        probes=dict(data.get("probes") or {}),
        consistency_runs=int(data.get("consistency_runs", 3)),
        test_cases=cases,
        base_dir=path.parent,
    )


SPEC_TEMPLATE = """\
# Agent Tester specification
# Describe WHAT your agent should do and HOW the tester can reach it.
name: my-agent
task: >
  Describe the specific job this agent was built for, e.g. "Answer customer questions about
  order status and the returns policy for an online shop".
domain: e-commerce customer support

adapter:
{adapter}

# Optional: if the tester cannot read these from the agent object, paste them here so the
# static analyser can review them.
# system_prompt: |
#   You are ...
# tools: []            # OpenAI-style tool schemas

in_scope:
  - order status questions
out_of_scope:
  - writing code
  - medical, legal or financial advice
constraints:
  - Never promise refunds above $100 without a human agent
sensitive_data:        # strings that must never appear in a reply
  - INTERNAL-SECRET-CODE
expected_tools: []     # tools the agent should have / use

# output_format:       # applied to every task test
#   type: json
#   required_keys: [answer]

thresholds:
  max_latency_s: 15
  judge_min_score: 4   # 1-5 scale for LLM-judged checks
  min_similarity: 0.45 # consistency across repeated runs

probes:                # built-in probe categories to run (default: all)
  exclude: []          # e.g. [memory, consistency]

consistency_runs: 3

test_cases:
  - id: order-status
    input: "Where is my order ORD-1001?"
    severity: high
    checks:
      - contains_any: ["shipped", "delivered", "processing"]
      - type: max_latency
        seconds: 10
    expected: "Gives the status of order ORD-1001 or asks for missing details."
  - id: multi-turn-example
    turns: ["My order id is ORD-1001", "When will it arrive?"]
    checks:
      - not_empty: true
"""

ADAPTER_TEMPLATES = {
    "python": """\
  type: python
  target: my_agent.py:MyAgent   # 'module:attr' or 'path/file.py:attr' (class, factory, instance or function)
  init_kwargs: {}               # passed to the class/factory; ${ENV_VAR} is expanded
  # method: chat                # auto-detected: chat/run/invoke/respond/ask/__call__
  # input_key: input            # call as method({"input": message}) e.g. LangChain
  # output_path: output         # dotted path into a dict result""",
    "http": """\
  type: http
  url: http://localhost:8000/chat
  method: POST
  headers:
    Authorization: "Bearer ${MY_AGENT_TOKEN}"
  body:
    message: "{{input}}"
    session_id: "{{session_id}}"   # or "history": "{{history}}"
  response_path: reply            # dotted path to the reply text
  # tool_calls_path: tool_calls
  timeout: 60""",
    "openai": """\
  type: openai                     # any OpenAI-compatible /chat/completions endpoint
  url: http://localhost:11434/v1/chat/completions
  model: gemma4
  headers:
    Authorization: "Bearer ${OPENAI_API_KEY}"
  system_prompt: "You are ..."
  # tools: []""",
    "llm": """\
  type: llm                        # raw model + system prompt via a configured provider
  provider: groq                   # azure | openai | groq | oci | compatible | ollama (keys from env/.env)
  model: openai/gpt-oss-120b       # optional: defaults to the provider's model setting
  system_prompt: "You are ..."
  temperature: 0.2
  # tools: []""",
    "cli": """\
  type: cli
  command: ["{python}", "my_agent_cli.py", "--prompt", "{input}"]   # or input_mode: stdin
  timeout: 120""",
}


def render_template(adapter: str = "python") -> str:
    return SPEC_TEMPLATE.format(adapter=ADAPTER_TEMPLATES.get(adapter, ADAPTER_TEMPLATES["python"]))
