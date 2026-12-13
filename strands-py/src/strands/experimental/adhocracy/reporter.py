"""Ordinary-agent entry point for an Adhocracy session."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING
from uuid import uuid4

from ...agent import Agent
from ...multiagent.base import Status
from ...tools.decorator import tool
from ...types.interrupt import InterruptResponse, InterruptResponseContent
from ...types.tools import AgentTool, ToolContext
from ._types import BlackboardValidationError

if TYPE_CHECKING:
    from ._types import AdhocracyResult
    from .adhocracy import Adhocracy


class AdhocracyReporter:
    """Give an ordinary Strands agent the restricted reporter tools.

    The reporter opens and observes a session, then returns its already-authorized report. It does
    not assign work, select a participant, route a turn, or resolve a disagreement.
    """

    def __init__(self, agent: Agent, adhocracy: Adhocracy) -> None:
        """Attach ``bb_open``, ``bb_status``, and ``bb_report`` to a reporter agent.

        Args:
            agent: Ordinary Strands agent used as the user-facing entry point.
            adhocracy: Adhocracy host that applies deterministic session policies.

        Raises:
            ValueError: If the agent already owns one of the reporter tool names.
        """
        self.agent = agent
        self.adhocracy = adhocracy
        if any(member.executor is agent for member in adhocracy.participants.values()):
            raise BlackboardValidationError("reporter agent must not also be a squad member executor")
        self._pending_results: dict[str, AdhocracyResult] = {}
        self.results: dict[str, AdhocracyResult] = {}
        self.tools = self._create_tools()
        names = {reporter_tool.tool_name for reporter_tool in self.tools}
        conflicts = sorted(names & set(agent.tool_registry.registry))
        if conflicts:
            raise ValueError(f"reporter agent has tools conflicting with Adhocracy reporter tools: {conflicts}")
        agent.tool_registry.process_tools(self.tools)

    def _create_tools(self) -> list[AgentTool]:
        """Create tools whose closures bind the reporter to one Adhocracy host."""
        reporter = self

        @tool(context=True)
        async def bb_open(request: str, tool_context: ToolContext, session_id: str | None = None) -> dict[str, object]:
            """Open and run an Adhocracy session without assigning work to any member.

            Args:
                request: User request to publish on the shared blackboard.
                tool_context: Framework-injected tool context.
                session_id: Optional caller-provided session identifier.
            """
            reporter._validate_context(tool_context)
            tool_use_id = tool_context.tool_use["toolUseId"]
            result = reporter._pending_results.get(tool_use_id)
            if result is None:
                resolved_session_id = session_id or str(uuid4())
                result = await reporter.adhocracy.invoke_async(
                    request,
                    session_id=resolved_session_id,
                    invocation_context=tool_context.invocation_context,
                )
            if result.status == Status.INTERRUPTED:
                reporter._pending_results[tool_use_id] = result
                response = tool_context.interrupt(
                    "adhocracy_session_warning",
                    reason={
                        "session_id": result.session_id,
                        "interrupts": [interrupt.to_dict() for interrupt in result.interrupts],
                    },
                )
                participant_responses: list[InterruptResponseContent] = [
                    InterruptResponseContent(
                        interruptResponse=InterruptResponse(
                            interruptId=interrupt.id,
                            response=reporter._response_for_interrupt(response, interrupt.id),
                        )
                    )
                    for interrupt in result.interrupts
                ]
                result = await reporter.adhocracy.invoke_async(
                    participant_responses,
                    session_id=result.session_id,
                    invocation_context=tool_context.invocation_context,
                )
                reporter._pending_results.pop(tool_use_id, None)
            reporter.results[result.session_id] = result
            return {
                "session_id": result.session_id,
                "status": result.status.value,
                "stop_reason": result.stop_reason,
            }

        @tool(context=True)
        async def bb_status(session_id: str, tool_context: ToolContext) -> dict[str, object]:
            """Read deterministic session status without changing participant activation.

            Args:
                session_id: Session to inspect.
                tool_context: Framework-injected tool context.
            """
            reporter._validate_context(tool_context)
            return asdict(await reporter.adhocracy.status(session_id))

        @tool(context=True)
        async def bb_report(session_id: str, tool_context: ToolContext) -> dict[str, object]:
            """Return the final report after the framework's stop policy allowed it.

            Args:
                session_id: Completed session to report.
                tool_context: Framework-injected tool context.

            Raises:
                BlackboardValidationError: If no final report exists.
            """
            reporter._validate_context(tool_context)
            entries = await reporter.adhocracy.store.snapshot(session_id)
            report_entry = next((entry for entry in reversed(entries) if entry.kind == "report"), None)
            if report_entry is None:
                raise BlackboardValidationError("session has no report because it has not reached terminal stop")
            return {"session_id": session_id, "report": report_entry.content, "entry_id": report_entry.entry_id}

        return [bb_open, bb_status, bb_report]

    @staticmethod
    def _response_for_interrupt(response: object, interrupt_id: str) -> object:
        """Select a per-interrupt response when the reporter receives a response mapping."""
        if isinstance(response, dict) and interrupt_id in response:
            return response[interrupt_id]
        return response

    def _validate_context(self, tool_context: ToolContext) -> None:
        """Reject direct calls and calls from an agent other than the bound reporter."""
        if tool_context.agent is not self.agent:
            raise BlackboardValidationError("reporter tool identity does not match the bound reporter agent")
