"""Tool surface an agent acts through, plus the trace RQ2 is measured from.

Design constraints that come straight from the research questions:

* the agent may call a tool **zero, one, or many** times per query --- so tools
  are stateless with respect to call order and every call carries its own
  provenance and latency;
* dispatch **never raises** on a bad call: an argument error is returned as a
  failed :class:`~linalg_rag.protocols.ToolResult` so the agent can repair it,
  and that repair behaviour is part of what RQ2 measures;
* repeated invocation must be bounded, because "at what latency cost" is half of
  RQ2 and an unbounded verify-regenerate loop has no measurable cost.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import Field

from linalg_rag.config import describe_component
from linalg_rag.protocols import AgentInvocable, ToolResult, ToolSpec
from linalg_rag.types import FrozenModel, ToolCall

__all__ = ["ToolBudget", "ToolBudgetExceeded", "ToolRegistry", "ToolTrace"]

#: The registry is not an experimental component: it has no parameters, so
#: there is nothing to hash and `"n/a"` says so rather than a digest of nothing.
_HARNESS_PROVENANCE = describe_component(
    None,
    {},
    component="agent_tools",
    implementation="linalg_rag.agent.tools.ToolRegistry",
    config_hash="n/a",
)


class ToolBudgetExceeded(RuntimeError):
    """Raised only when a caller asks for strict budget enforcement."""


class ToolBudget(FrozenModel):
    """Per-query cap on tool invocations.

    A cap is an experimental parameter, not a safety valve: the number of
    retrieval and verification calls the agent is allowed is part of the
    configuration whose cost RQ2 reports.
    """

    max_calls_total: int | None = Field(default=None, ge=1)
    max_calls_per_tool: Mapping[str, int] = Field(default_factory=dict)


class ToolTrace:
    """Ordered record of what the agent actually did.

    Feeds ``Solution.tool_calls``. Retrieval attribution (curricular alignment)
    and the RQ2 latency accounting both read this, which is why it records every
    call including the failed ones.
    """

    def __init__(self) -> None:
        self._calls: list[ToolCall] = []

    def record(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        result: ToolResult,
    ) -> ToolCall:
        call = ToolCall(
            sequence=len(self._calls),
            tool_name=tool_name,
            arguments=dict(arguments),
            latency_ms=result.latency_ms,
            succeeded=result.succeeded,
            summary=result.error if not result.succeeded else None,
        )
        self._calls.append(call)
        return call

    def calls(self) -> tuple[ToolCall, ...]:
        return tuple(self._calls)

    def count(self, tool_name: str | None = None) -> int:
        if tool_name is None:
            return len(self._calls)
        return sum(1 for call in self._calls if call.tool_name == tool_name)

    def __iter__(self) -> Iterator[ToolCall]:
        return iter(self._calls)

    def __len__(self) -> int:
        return len(self._calls)


class ToolRegistry:
    """Names to agent-invocable components, with budget accounting.

    Holds :class:`~linalg_rag.protocols.AgentInvocable` implementations --- in
    practice the retriever and the verification tool, the two stages this thesis
    puts under agent control.
    """

    def __init__(self, budget: ToolBudget | None = None) -> None:
        self._tools: dict[str, AgentInvocable] = {}
        self.budget = budget or ToolBudget()

    def register(self, tool: AgentInvocable) -> None:
        spec = tool.tool_spec()
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._tools[spec.name] = tool

    def specs(self) -> tuple[ToolSpec, ...]:
        """Specs to offer the model, in a stable order.

        Sorted by name so the prompt is byte-identical across runs with the same
        configuration; a set-iteration-ordered tool list would make generation
        non-reproducible for reasons unrelated to the model.
        """
        return tuple(tool.tool_spec() for _, tool in sorted(self._tools.items()))

    def _budget_error(self, tool_name: str, trace: ToolTrace) -> str | None:
        per_tool = self.budget.max_calls_per_tool.get(tool_name)
        if per_tool is not None and trace.count(tool_name) >= per_tool:
            return f"budget exhausted: {tool_name} may be called at most {per_tool} time(s)"
        total = self.budget.max_calls_total
        if total is not None and len(trace) >= total:
            return f"budget exhausted: at most {total} tool call(s) per query"
        return None

    def dispatch(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        trace: ToolTrace,
        *,
        strict_budget: bool = False,
    ) -> ToolResult:
        """Invoke a tool, record the call, and return a result --- never raise.

        Unknown tool names, budget exhaustion and implementation errors all come
        back as ``succeeded=False`` results. The agent is expected to read the
        error and adapt; aborting the trajectory would discard exactly the
        recovery behaviour RQ2 exists to measure.
        """
        budget_error = self._budget_error(tool_name, trace)
        if budget_error is not None:
            if strict_budget:
                raise ToolBudgetExceeded(budget_error)
            result = ToolResult(
                tool_name=tool_name,
                succeeded=False,
                content=budget_error,
                error=budget_error,
                provenance=_HARNESS_PROVENANCE,
            )
            trace.record(tool_name, arguments, result)
            return result

        tool = self._tools.get(tool_name)
        if tool is None:
            known = ", ".join(sorted(self._tools)) or "(none)"
            message = f"unknown tool {tool_name!r}; available tools: {known}"
            result = ToolResult(
                tool_name=tool_name,
                succeeded=False,
                content=message,
                error=message,
                provenance=_HARNESS_PROVENANCE,
            )
            trace.record(tool_name, arguments, result)
            return result

        started = time.perf_counter()
        try:
            result = tool.invoke(arguments)
        # Broad by design: a tool crash must not end the trajectory. The agent is
        # given the error text and may adapt, which is behaviour RQ2 measures.
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            message = f"{type(exc).__name__}: {exc}"
            result = ToolResult(
                tool_name=tool_name,
                succeeded=False,
                content=message,
                error=message,
                latency_ms=elapsed,
                provenance=_HARNESS_PROVENANCE,
            )

        trace.record(tool_name, arguments, result)
        return result
