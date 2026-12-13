"""Transport-neutral squad member execution for the experimental Adhocracy pattern."""

from __future__ import annotations

import asyncio
import copy
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from ...agent import Agent, AgentResult
from ...agent.state import AgentState
from ...hooks.events import AfterNodeCallEvent
from ...multiagent.base import NodeResult, Status
from ...types._events import (
    MultiAgentNodeInterruptEvent,
    MultiAgentNodeStartEvent,
    MultiAgentNodeStopEvent,
    MultiAgentNodeStreamEvent,
)
from ...types.content import Messages, SystemContentBlock
from ...types.event_loop import Metrics, Usage
from ...types.multiagent import MultiAgentInput
from ...types.tools import ToolContext
from ._types import (
    AdhocracyCycleMetric,
    BlackboardEntry,
    BlackboardSessionStoppedError,
    BlackboardValidationError,
    EntryKind,
    EntryMode,
    EntrySeverity,
    PostKind,
    SquadMember,
    StopDecision,
)
from .store import BlackboardCursor
from .tools import _reset_active_cycle, _set_active_cycle

if TYPE_CHECKING:
    from .adhocracy import Adhocracy, _SessionRuntime


@dataclass
class MemberRuntimeState:
    """Mutable state owned by one squad member for one Adhocracy session."""

    member: SquadMember
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cursor: BlackboardCursor | None = None
    turn: int = 0
    cycles: int = 0
    claims: dict[str, str] = field(default_factory=dict)
    initial_messages: Messages | None = None
    initial_state: AgentState | None = None
    initial_model_state: dict[str, Any] | None = None
    initial_system_prompt: list[SystemContentBlock] | None = None
    cumulative_usage: Usage = field(default_factory=lambda: Usage(inputTokens=0, outputTokens=0, totalTokens=0))
    cumulative_metrics: Metrics = field(default_factory=lambda: Metrics(latencyMs=0))
    last_cycle_usage: Usage = field(default_factory=lambda: Usage(inputTokens=0, outputTokens=0, totalTokens=0))
    cumulative_model_calls: int = 0
    last_cycle_model_calls: int = 0
    protocol_input_tokens_estimate: int = 0
    roster_input_tokens_estimate: int = 0
    board_input_tokens_estimate: int = 0
    tool_schema_tokens_estimate: int = 0

    @classmethod
    def capture(cls, member: SquadMember) -> MemberRuntimeState:
        """Capture the reset point and accounting baseline for a member executor."""
        state = cls(member=member)
        if not isinstance(member.executor, Agent):
            return state
        state.initial_messages = copy.deepcopy(member.executor.messages)
        state.initial_state = AgentState(member.executor.state.get())
        state.initial_model_state = copy.deepcopy(member.executor._model_state)
        state.initial_system_prompt = copy.deepcopy(member.executor.system_prompt_content)
        state.cumulative_usage = Usage(
            inputTokens=member.executor.event_loop_metrics.accumulated_usage["inputTokens"],
            outputTokens=member.executor.event_loop_metrics.accumulated_usage["outputTokens"],
            totalTokens=member.executor.event_loop_metrics.accumulated_usage["totalTokens"],
        )
        if "cacheReadInputTokens" in member.executor.event_loop_metrics.accumulated_usage:
            state.cumulative_usage["cacheReadInputTokens"] = member.executor.event_loop_metrics.accumulated_usage[
                "cacheReadInputTokens"
            ]
        if "cacheWriteInputTokens" in member.executor.event_loop_metrics.accumulated_usage:
            state.cumulative_usage["cacheWriteInputTokens"] = member.executor.event_loop_metrics.accumulated_usage[
                "cacheWriteInputTokens"
            ]
        state.cumulative_metrics = Metrics(
            latencyMs=member.executor.event_loop_metrics.accumulated_metrics["latencyMs"]
        )
        state.cumulative_model_calls = member.executor.event_loop_metrics.cycle_count
        return state


@dataclass
class MemberCycleResult:
    """Result and entries produced by one transport-independent member cycle."""

    result: AgentResult | None
    entries: list[BlackboardEntry]
    node_result: NodeResult | None = None
    decision: StopDecision | None = None
    cycle_metric: AdhocracyCycleMetric | None = None


class _ActiveCycle:
    """Framework-owned tool context bound during one runner invocation."""

    def __init__(
        self,
        host: Adhocracy,
        session: _SessionRuntime,
        member_state: MemberRuntimeState,
    ) -> None:
        self.host = host
        self.session = session
        self.member_state = member_state
        self.executor = member_state.member.executor
        self.entries: list[BlackboardEntry] = []
        self.action_count = 0

    async def tool_read(self, kinds: set[EntryKind] | None, limit: int) -> list[BlackboardEntry]:
        """Read the bounded context visible to this member."""
        if limit < 1:
            raise BlackboardValidationError("bb_read limit must be at least 1")
        maximum = min(limit, self.host.config.context_entries)
        entries = await self.host._select_context(self.session, self.member_state.member.name)
        if kinds is not None:
            entries = [entry for entry in entries if entry.kind in kinds]
        return entries[-maximum:]

    async def tool_post(
        self,
        kind: PostKind,
        content: str,
        claim_ref: str | None,
    ) -> BlackboardEntry:
        """Post exploratory analysis or enforce a winning claim for a result."""
        topic: str | None = None
        if kind == "result":
            if claim_ref is None or claim_ref not in self.member_state.claims.values():
                raise BlackboardValidationError("result entries require an active claim owned by this member")
            topic = next(
                claimed_topic for claimed_topic, intent_id in self.member_state.claims.items() if intent_id == claim_ref
            )
        entry = await self.host._append_participant_entry(
            self.session,
            self.member_state,
            kind=kind,
            content=content,
            provenance="llm",
            ref=claim_ref,
        )
        if topic is not None:
            del self.member_state.claims[topic]
        self.entries.append(entry)
        return entry

    async def tool_comment(self, ref: str, content: str) -> BlackboardEntry:
        """Post at most one model-authored comment per member and referenced entry."""
        entries = await self.host.store.snapshot(self.session.session_id)
        existing = next(
            (
                entry
                for entry in entries
                if entry.kind == "comment" and entry.author == self.member_state.member.name and entry.ref == ref
            ),
            None,
        )
        if existing is not None:
            return existing
        entry = await self.host._append_participant_entry(
            self.session,
            self.member_state,
            kind="comment",
            content=content,
            provenance="llm",
            ref=ref,
        )
        self.entries.append(entry)
        return entry

    async def tool_claim(
        self,
        topic: str,
        ref: str | None,
        entry_id: str,
    ) -> tuple[bool, BlackboardEntry | None, bool]:
        """Attempt a store-level claim and report whether a new intent was published."""
        normalized_topic = topic.strip()
        author = self.member_state.member.name
        entries = await self.host.store.snapshot(self.session.session_id)
        matching_intents = [entry for entry in entries if entry.kind == "intent" and entry.content == normalized_topic]
        completed_intent_ids = {entry.ref for entry in entries if entry.kind == "result" and entry.ref is not None}
        if any(intent.entry_id in completed_intent_ids for intent in matching_intents):
            return False, None, False
        existing_intent_id = self.member_state.claims.get(normalized_topic)
        if existing_intent_id is not None:
            existing = next((entry for entry in matching_intents if entry.entry_id == existing_intent_id), None)
            return True, existing, False
        unfinished_own_intent = next(
            (
                entry
                for entry in matching_intents
                if entry.author == author and entry.entry_id not in completed_intent_ids
            ),
            None,
        )
        if unfinished_own_intent is not None:
            self.member_state.claims[normalized_topic] = unfinished_own_intent.entry_id
            return True, unfinished_own_intent, False
        if len(self.member_state.claims) >= self.host.config.max_active_claims_per_member:
            raise BlackboardValidationError(
                f"member already holds {self.host.config.max_active_claims_per_member} active claim(s)"
            )
        if ref is not None:
            entries = await self.host.store.snapshot(self.session.session_id)
            if not any(entry.entry_id == ref for entry in entries):
                raise BlackboardValidationError(f"entry ref '{ref}' does not exist in this session")
        claimed = await self.host.store.claim(self.session.session_id, normalized_topic, author)
        if not claimed:
            return False, None, False
        entry = await self.host._append_participant_entry(
            self.session,
            self.member_state,
            kind="intent",
            content=normalized_topic,
            provenance="llm",
            ref=ref,
            entry_id=entry_id,
        )
        self.member_state.claims[normalized_topic] = entry.entry_id
        self.entries.append(entry)
        return True, entry, True

    async def tool_send(
        self,
        content: str,
        to: str | None,
        mode: EntryMode,
        severity: EntrySeverity,
        ref: str | None,
        timeout: float | None,
        entry_id: str,
    ) -> BlackboardEntry:
        """Send a message through the host's configured transport."""
        entry = await self.host._send_message(
            self,
            content,
            to,
            mode,
            severity,
            ref,
            timeout,
            entry_id,
        )
        self.entries.append(entry)
        return entry

    async def tool_ack(self, ref: str, response: object) -> BlackboardEntry:
        """Acknowledge a resumed warning without letting the model forge metadata."""
        entry = await self.host._append_participant_entry(
            self.session,
            self.member_state,
            kind="ack",
            content=json.dumps(response, ensure_ascii=False, default=str),
            provenance="llm",
            ref=ref,
        )
        self.entries.append(entry)
        return entry

    def complete_action(self, tool_context: ToolContext) -> None:
        """End the agent invocation when the configured write-action boundary is reached."""
        self.action_count += 1
        limit = self.host.config.max_writes_per_cycle
        if limit is not None and self.action_count >= limit:
            tool_context.agent.cancel(
                message="Blackboard action recorded; observe the board again before another action.",
                after_current_tools=True,
            )

    async def tool_pass(self, reason: str) -> BlackboardEntry:
        """Post a pass entry."""
        entry = await self.host._append_participant_entry(
            self.session,
            self.member_state,
            kind="pass",
            content=reason.strip() or "No useful action for the current board state.",
            provenance="llm",
        )
        self.entries.append(entry)
        return entry


class SquadMemberRunner:
    """Execute the same member cycle behind local or remote activation transports."""

    def __init__(self, host: Adhocracy, state: MemberRuntimeState) -> None:
        """Bind one member's state to cloud-neutral Adhocracy services."""
        self.host = host
        self.state = state

    async def run_cycle(self, session: _SessionRuntime) -> MemberCycleResult:
        """Run one observe-decide-write cycle under the member execution lock."""
        async with self.state.lock:
            if session.stop_event.is_set():
                return MemberCycleResult(None, [])
            early_outcome = await self.host._before_cycle(session, self.state)
            if early_outcome is not None:
                return early_outcome
            member = self.state.member

            is_resume = (
                session.resuming
                and session.interrupted_participant == member.name
                and session.resume_prompt is not None
            )
            if not is_resume:
                self.state.turn += 1
                self.state.cycles += 1
            start_time = time.time()
            await session.event_queue.put(MultiAgentNodeStartEvent(member.name, "agent"))
            cycle = _ActiveCycle(self.host, session, self.state)
            token = _set_active_cycle(cycle)
            result: AgentResult | None = None
            try:
                cursor = await self.host._reader_cursor(session, self.state)
                _, next_cursor = await self.host.store.read(
                    session.session_id,
                    cursor,
                    member.name,
                    limit=max(self.host.config.context_entries, 100),
                )
                if is_resume:
                    prompt = cast(MultiAgentInput, session.resume_prompt)
                else:
                    self.host._reset_agent(self.state)
                    prompt = await self.host._build_context_prompt(session, self.state)
                async for event in member.executor.stream_async(
                    prompt,
                    invocation_state=session.invocation_state,
                    invocation_context=session.invocation_context,
                ):
                    await session.event_queue.put(MultiAgentNodeStreamEvent(member.name, event))
                    if "result" in event:
                        result = event["result"]
                if result is None:
                    raise ValueError(f"participant '{member.name}' did not produce a result event")
                if member.mode == "proxy":
                    await self.host._record_proxy_output(cycle, result)
                node_result = self.host._record_completed_cycle(self.state, result, start_time)
                self.host.state.execution_order.append(member.name)
                await session.event_queue.put(MultiAgentNodeStopEvent(member.name, node_result))
                if node_result.status == Status.FAILED:
                    await self._record_limit_failure(session, cycle, node_result)
                    cycle_metric = await self.host._record_cycle_metric(session, self.state, cycle.entries)
                    return MemberCycleResult(
                        result,
                        list(cycle.entries),
                        node_result=node_result,
                        decision=session.decision,
                        cycle_metric=cycle_metric,
                    )
                if result.stop_reason == "interrupt":
                    await self._record_interrupt(session, result)
                else:
                    await self.host._commit_reader_cursor(session, self.state, next_cursor)
                    if is_resume:
                        session.resume_prompt = None
                        session.interrupted_participant = None
                cycle_metric = await self.host._record_cycle_metric(session, self.state, cycle.entries)
                return MemberCycleResult(
                    result,
                    list(cycle.entries),
                    node_result=node_result,
                    decision=session.decision if session.decision.should_stop else None,
                    cycle_metric=cycle_metric,
                )
            except Exception as error:
                return await self._record_failure(session, cycle, start_time, error)
            finally:
                _reset_active_cycle(token)
                if self.host.state.status != Status.INTERRUPTED:
                    await self.host.hooks.invoke_callbacks_async(
                        AfterNodeCallEvent(
                            self.host,
                            member.name,
                            session.invocation_state,
                            invocation_context=session.invocation_context,
                        )
                    )

    async def _record_limit_failure(
        self,
        session: _SessionRuntime,
        cycle: _ActiveCycle,
        node_result: Any,
    ) -> None:
        """Stop the session when a shared invocation limit ends a member call."""
        try:
            error_entry = await self.host._append_participant_entry(
                session,
                self.state,
                kind="message",
                content=str(node_result.result),
                provenance="tool",
                severity="error",
            )
            cycle.entries.append(error_entry)
        except BlackboardSessionStoppedError:
            pass
        member_name = self.state.member.name
        session.decision = self.host._limit_stop_decision(member_name)
        session.stop_event.set()

    async def _record_interrupt(self, session: _SessionRuntime, result: AgentResult) -> None:
        """Record an agent interrupt for transport-independent resumption."""
        interrupts = list(result.interrupts or [])
        member_name = self.state.member.name
        self.host.state.status = Status.INTERRUPTED
        self.host.state.interrupts.extend(interrupts)
        session.interrupted_participant = member_name
        session.interrupt_from_hook = False
        session.decision = self.host._interrupt_stop_decision(member_name)
        session.stop_event.set()
        await session.event_queue.put(MultiAgentNodeInterruptEvent(member_name, interrupts))

    async def _record_failure(
        self,
        session: _SessionRuntime,
        cycle: _ActiveCycle,
        start_time: float,
        error: Exception,
    ) -> MemberCycleResult:
        """Record an execution failure and end this session."""
        member_name = self.state.member.name
        execution_time = round((time.time() - start_time) * 1000)
        node_result = self.host._record_failed_cycle(member_name, error, execution_time)
        await session.event_queue.put(MultiAgentNodeStopEvent(member_name, node_result))
        try:
            error_entry = await self.host._append_participant_entry(
                session,
                self.state,
                kind="message",
                content=f"Participant cycle failed: {type(error).__name__}: {error}",
                provenance="tool",
                severity="error",
            )
            cycle.entries.append(error_entry)
        except BlackboardSessionStoppedError:
            pass
        session.decision = self.host._failure_stop_decision(member_name)
        session.stop_event.set()
        cycle_metric = await self.host._record_cycle_metric(session, self.state, cycle.entries)
        return MemberCycleResult(
            None,
            list(cycle.entries),
            node_result=node_result,
            decision=session.decision,
            cycle_metric=cycle_metric,
        )
