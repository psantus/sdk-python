"""Parity tests for independently hosted direct squad member workers."""

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from strands import Agent
from strands.experimental.adhocracy import (
    Adhocracy,
    AdhocracyConfig,
    AdhocracyWorker,
    BlackboardEntry,
    InMemoryBlackboardStore,
    MemberCycleHandler,
    MemberCycleRequest,
    MemberCycleResult,
    MemberCycleTransport,
    SquadIdentity,
    SquadMember,
    SquadMemberRunner,
    should_stop,
)
from strands.multiagent.base import Status
from strands.types.content import Message
from tests.fixtures.mocked_model_provider import MockedModelProvider


def _tool_use(name: str, tool_use_id: str, tool_input: dict[str, Any]) -> Message:
    return {
        "role": "assistant",
        "content": [{"toolUse": {"name": name, "toolUseId": tool_use_id, "input": tool_input}}],
    }


def _text(content: str) -> Message:
    return {"role": "assistant", "content": [{"text": content}]}


def _member(name: str) -> SquadMember:
    claim_id = f"{name}-claim"
    responses = [
        _tool_use("bb_claim", claim_id, {"topic": "security-review"}),
        _tool_use(
            "bb_post",
            f"{name}-result",
            {
                "kind": "result",
                "content": f"security result from {name}",
                "claim_ref": f"claim:{claim_id}",
            },
        ),
        _tool_use("bb_pass", f"{name}-pass", {"reason": "cycle complete"}),
        _text("complete"),
        _tool_use("bb_pass", f"{name}-second-pass", {"reason": "review complete"}),
        _text("complete again"),
    ]
    agent = Agent(
        name=name,
        description=f"{name} architecture specialist",
        model=MockedModelProvider(responses),
        callback_handler=None,
        context_manager=False,
    )
    return SquadMember(name, agent)


@pytest.mark.asyncio
async def test_independent_workers_share_store_and_use_same_member_runner() -> None:
    store = InMemoryBlackboardStore()
    session_id = "distributed-session"
    config = AdhocracyConfig(
        max_entries=30,
        summary_interval=30,
        cursor_mode="store",
    )
    roster = [
        SquadIdentity("alice", "security specialist"),
        SquadIdentity("bob", "reliability specialist"),
    ]
    await store.create_session(session_id)
    await store.append(
        session_id,
        BlackboardEntry(
            session_id=session_id,
            author="reporter",
            kind="request",
            content="Review the architecture",
            provenance="llm",
            turn=0,
        ),
    )
    alice = AdhocracyWorker(_member("alice"), roster, store=store, config=config)
    bob = AdhocracyWorker(_member("bob"), roster, store=store, config=config)
    request = MemberCycleRequest(session_id=session_id)

    await asyncio.gather(alice.run_cycle(request), bob.run_cycle(request))
    await asyncio.gather(alice.run_cycle(request), bob.run_cycle(request))

    entries = await store.snapshot(session_id)
    intents = [entry for entry in entries if entry.kind == "intent"]
    results = [entry for entry in entries if entry.kind == "result"]
    decision = should_stop(entries, ["alice", "bob"], config, elapsed_seconds=1, total_tokens=0)

    assert isinstance(alice.host._active_session, type(None))
    assert all(isinstance(session.member_runners["alice"], SquadMemberRunner) for session in alice._sessions.values())
    assert len(intents) == 1
    assert len(results) == 1
    assert results[0].author == intents[0].author
    assert results[0].ref == intents[0].entry_id
    assert decision.should_stop is True
    assert decision.reason == "quiescence"


class WorkerTransportFactory:
    """Simulate a remote transport by invoking an independently hosted worker."""

    def __init__(self, worker: AdhocracyWorker) -> None:
        self.worker = worker

    def __call__(
        self,
        handlers: Mapping[str, MemberCycleHandler],
        *,
        session_id: str,
        **kwargs: Any,
    ) -> MemberCycleTransport:
        worker = self.worker

        class WorkerTransport:
            async def invoke(
                self,
                member: str,
                request: MemberCycleRequest,
                *,
                timeout: float | None = None,
                **kwargs: Any,
            ) -> MemberCycleResult:
                assert member == worker.member.name
                if timeout is None:
                    return await worker.run_cycle(request)
                return await asyncio.wait_for(worker.run_cycle(request), timeout=timeout)

        return WorkerTransport()


@pytest.mark.asyncio
async def test_direct_member_transport_uses_same_runner_as_mono_runtime() -> None:
    store = InMemoryBlackboardStore()
    config = AdhocracyConfig(max_entries=10, summary_interval=10, cursor_mode="store")
    roster = [SquadIdentity("remote", "remote architecture specialist")]
    worker = AdhocracyWorker(_member("remote"), roster, store=store, config=config)
    placeholder = Agent(
        name="remote-placeholder",
        model=MockedModelProvider([_text("must not execute")]),
        callback_handler=None,
        context_manager=False,
    )
    reporter_host = Adhocracy(
        [SquadMember("remote", placeholder, mode="direct")],
        roster=roster,
        store=store,
        transport_factory=WorkerTransportFactory(worker),
        config=config,
    )

    tru_result = await reporter_host.invoke_async("Review")

    assert tru_result.status == Status.COMPLETED
    assert tru_result.stop_reason == "quiescence"
    assert tru_result.results["remote"].execution_count == 1
    assert len(tru_result.cycle_metrics) == 1
    assert tru_result.cycle_metrics[0].member == "remote"
    assert [entry.kind for entry in tru_result.entries] == [
        "request",
        "join",
        "intent",
        "result",
        "pass",
        "report",
    ]
    assert isinstance(worker._sessions[tru_result.session_id].member_runners["remote"], SquadMemberRunner)
