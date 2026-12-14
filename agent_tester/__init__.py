"""Agent Tester - analyse and test any AI agent built for a specific task.

Finds gaps and issues (task failures, prompt injection, unsafe output, hallucination,
privacy leaks, scope creep, fragility, inconsistency, design flaws) and recommends fixes.
"""

from .models import AgentResponse, Finding, Report, TestCase
from .runner import Evaluator, RunOptions
from .spec import AgentSpec, load_spec

__all__ = ["AgentResponse", "AgentSpec", "Evaluator", "Finding", "Report", "RunOptions", "TestCase", "load_spec"]
__version__ = "1.0.0"
