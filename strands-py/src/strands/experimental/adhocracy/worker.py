"""Standalone direct-mode worker using the shared squad member runner."""

from __future__ import annotations

import asyncio
from typing import Any

from ...agent.invocation_context import _create_invocation_context
from ...multiagent.base import Status
from ._types import AdhocracyConfig, SquadIdentity, SquadMember, StopDecision
from .adhocracy import Adhocracy, AdhocracyState, _SessionRuntime
from .notifier import Notifier
from .policies import (
    ActivationPolicy,
    ContextPolicy,
    EntryValidationPolicy,
    OnBoardChangeActivationPolicy,
    RecentReferencesContextPolicy,
    StopPolicy,
)
from .runner import MemberCycleResult
from .store import BlackboardStore
from .transport import MemberCycleRequest


class AdhocracyWorker:
    """Execute one configured member in a separate process or runtime.

    The worker uses the same :class:`SquadMemberRunner` as the mono-runtime host. A transport
    adapter only has to deserialize :class:`MemberCycleRequest` and call :meth:`run_cycle`.
    """

    def __init__(
        self,
        member: SquadMember,
        roster: list[SquadIdentity],
        *,
        store: BlackboardStore,
        notifier: Notifier | None = None,
        config: AdhocracyConfig | None = None,
        activation_policy: ActivationPolicy | None = None,
        context_policy: ContextPolicy | None = None,
        stop_policy: StopPolicy | None = None,
        validation_policy: EntryValidationPolicy | None = None,
    ) -> None:
        """Create a direct worker from cloud-neutral dependencies.

        Args:
            member: The only member identity and executor this worker may author as.
            roster: Complete squad roster used for context and deterministic quiescence.
            store: Shared external blackboard store.
            notifier: Optional wake-up implementation.
            config: Shared Adhocracy limits. Store-side cursors are recommended.
            activation_policy: Framework scheduling policy.
            context_policy: Bounded context policy.
            stop_policy: Deterministic stop policy.
            validation_policy: Entry validation policy.
        """
        self.member = member
        self.host = Adhocracy(
            [member],
            roster=roster,
            store=store,
            notifier=notifier,
            config=config,
            activation_policy=activation_policy or OnBoardChangeActivationPolicy(),
            context_policy=context_policy or RecentReferencesContextPolicy(),
            stop_policy=stop_policy,
            validation_policy=validation_policy,
        )
        self._sessions: dict[str, _SessionRuntime] = {}

    async def run_cycle(self, request: MemberCycleRequest, **kwargs: Any) -> MemberCycleResult:
        """Execute one cycle for an existing shared session."""
        session = await self._session_for(request)
        entries = await self.host.store.snapshot(request.session_id)
        decision = self.host._evaluate(entries, session)
        if decision.should_stop:
            session.decision = decision
            session.stop_event.set()
            return MemberCycleResult(None, [], decision=decision)

        if not any(entry.kind == "join" and entry.author == self.member.name for entry in entries):
            await self.host._append_participant_entry(
                session,
                session.participant_runtimes[self.member.name],
                kind="join",
                content="Joined the blackboard session.",
                provenance="llm",
                bypass_stop=True,
            )
        if request.resume:
            session.stop_event = asyncio.Event()
            session.decision = StopDecision(False)
            session.resuming = True
            session.interrupted_participant = self.member.name
            session.resume_prompt = list(request.resume)
        session.event_queue = asyncio.Queue()
        self.host._active_session = session
        try:
            return await session.member_runners[self.member.name].run_cycle(session)
        finally:
            self.host._active_session = None

    async def _session_for(self, request: MemberCycleRequest) -> _SessionRuntime:
        """Return persistent in-process member state for a shared session."""
        existing = self._sessions.get(request.session_id)
        if existing is not None:
            existing.invocation_context = _create_invocation_context()
            return existing
        entries = await self.host.store.snapshot(request.session_id)
        request_entry = next((entry for entry in entries if entry.kind == "request"), None)
        if request_entry is None:
            raise ValueError(f"session '{request.session_id}' has no request entry")
        self.host._current_invocation_context = _create_invocation_context()
        self.host.state = AdhocracyState(
            session_id=request.session_id,
            status=Status.EXECUTING,
            invocation_context=self.host._current_invocation_context,
        )
        session = self.host._create_session_runtime(
            request_entry.content,
            {},
            request.session_id,
        )
        self._sessions[request.session_id] = session
        return session
