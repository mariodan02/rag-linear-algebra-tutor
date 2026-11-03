"""The agent layer: deciding *when* to retrieve, verify, and regenerate.

This is the architectural claim of the thesis --- retrieval and verification are
tools under agent control, not fixed pipeline positions --- and it is the subject
of RQ2. Two parts: the tool surface the agent acts through (a registry, a call
budget, and the trace RQ2's latency and regeneration counts are computed from),
the verify-and-regenerate loop itself (D114, D117, D118), which reads the
verifier's verdicts and sends a solution back to be repaired, and the search
turn in front of each pass that writes steps, where the model decides whether
to read the book and with what query.
"""

from __future__ import annotations

from linalg_rag.agent.loop import (
    Attempt,
    LoopRules,
    LoopRun,
    StopReason,
    VerifyRegenerateLoop,
    load_loop_notes,
    plan_repair,
)
from linalg_rag.agent.search import SearchRecord, SearchTurn
from linalg_rag.agent.tools import ToolBudget, ToolRegistry, ToolTrace

__all__ = [
    "Attempt",
    "LoopRules",
    "LoopRun",
    "SearchRecord",
    "SearchTurn",
    "StopReason",
    "ToolBudget",
    "ToolRegistry",
    "ToolTrace",
    "VerifyRegenerateLoop",
    "load_loop_notes",
    "plan_repair",
]
