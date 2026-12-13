"""Tests for Adhocracy messaging semantics."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from strands import Agent
from strands.experimental.adhocracy import (
    Adhocracy,
    AdhocracyConfig,
    BlackboardDeadlockError,
    SquadMember,
)
from strands.multiagent.base import Status
from strands.types.content import Message, Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec
from tests.fixtures.mocked_model_provider import MockedModelProvider


def _tool_use(name: str, tool_use_id: str, tool_input: dict[str, Any]) -> Message:
    return {
        "role": "assistant",
        "content": [{"toolUse": {"name": name, "toolUseId": tool_use_id, "input": tool_input}}],
    }


def _text(content: str) -> Message:
    return {"role": "assistant", "content": [{"text": content}]}


def _agent(name: str, responses: list[Message], *, model: MockedModelProvider | None = None) -> Agent:
    return Agent(
        name=name,
        model=model or MockedModelProvider(responses),
        callback_handler=None,
        context_manager=False,
    )


class DelayedMockedModelProvider(MockedModelProvider):
    """Mock provider that blocks each model call long enough to test timeouts."""

    def __init__(self, responses: list[Message], delay: float) -> None:
        super().__init__(responses)
        self.delay = delay

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        tool_choice: ToolChoice | None = None,
        *,
        system_prompt_content: list[SystemContentBlock] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamEvent, None]:
        await asyncio.sleep(self.delay)
        async for event in super().stream(
            messages,
            tool_specs,
            system_prompt,
            tool_choice,
            system_prompt_content=system_prompt_content,
            **kwargs,
        ):
            yield event


@pytest.mark.asyncio
async def test_synchronous_message_records_request_and_correlated_response() -> None:
    sender = _agent(
        "sender-executor",
        [
            _tool_use(
                "bb_send",
                "send-1",
                {"content": "Need a review", "to": "reviewer", "mode": "sync", "timeout": 1.0},
            ),
            _text("review received"),
            _tool_use("bb_pass", "sender-pass", {"reason": "review incorporated"}),
            _text("sender passed"),
        ],
    )
    reviewer = _agent(
        "reviewer-executor",
        [
            _tool_use("bb_pass", "initial-pass", {"reason": "waiting for a request"}),
            _text("initial pass"),
            _text("The proposal needs a smaller blast radius."),
            _tool_use("bb_pass", "final-pass", {"reason": "review delivered"}),
            _text("final pass"),
        ],
    )
    adhocracy = Adhocracy(
        [SquadMember("sender", sender), SquadMember("reviewer", reviewer)],
        config=AdhocracyConfig(max_entries=30, summary_interval=30),
    )

    tru_result = await adhocracy.invoke_async("Review the proposal")
    messages = [entry for entry in tru_result.entries if entry.kind == "message"]
    request = next(entry for entry in messages if entry.author == "sender")
    response = next(entry for entry in messages if entry.author == "reviewer")

    assert tru_result.status == Status.COMPLETED
    assert request.to == "reviewer"
    assert request.mode == "sync"
    assert response.to == "sender"
    assert response.ref == request.entry_id
    assert response.content == "The proposal needs a smaller blast radius."


@pytest.mark.asyncio
async def test_synchronous_message_timeout_is_explicit_and_does_not_block_session() -> None:
    sender = _agent(
        "sender-executor",
        [
            _tool_use(
                "bb_send",
                "send-timeout",
                {"content": "Need a review", "to": "reviewer", "mode": "sync", "timeout": 0.01},
            ),
            _text("timeout observed"),
        ],
    )
    delayed_model = DelayedMockedModelProvider([_text("too late")], delay=0.2)
    reviewer = _agent("reviewer-executor", [], model=delayed_model)
    adhocracy = Adhocracy(
        [SquadMember("sender", sender), SquadMember("reviewer", reviewer)],
        config=AdhocracyConfig(max_entries=20, summary_interval=20, execution_timeout=2),
    )

    tru_result = await asyncio.wait_for(adhocracy.invoke_async("Review"), timeout=1)
    errors = [entry for entry in tru_result.entries if entry.kind == "message" and entry.severity == "error"]

    assert tru_result.status == Status.FAILED
    assert tru_result.stop_reason == "error"
    assert any("timed out" in entry.content for entry in errors)


@pytest.mark.asyncio
async def test_wait_graph_rejects_mutual_synchronous_dependency() -> None:
    adhocracy = Adhocracy(
        [
            SquadMember("alice", _agent("alice", [_text("unused")])),
            SquadMember("bob", _agent("bob", [_text("unused")])),
        ]
    )
    await adhocracy._add_sync_edge("alice", "bob")

    with pytest.raises(BlackboardDeadlockError, match="deadlock detected.*bob.*alice"):
        await adhocracy._add_sync_edge("bob", "alice")

    await adhocracy._remove_sync_edge("alice", "bob")


@pytest.mark.asyncio
async def test_mutual_synchronous_messages_fail_with_audited_deadlock_error() -> None:
    alice = _agent(
        "alice-executor",
        [
            _tool_use(
                "bb_send",
                "alice-send",
                {"content": "ask bob", "to": "bob", "mode": "sync", "timeout": 1.0},
            ),
            _text("alice done"),
        ],
    )
    bob = _agent(
        "bob-executor",
        [
            _tool_use(
                "bb_send",
                "bob-send",
                {"content": "ask alice", "to": "alice", "mode": "sync", "timeout": 1.0},
            ),
            _text("bob done"),
        ],
    )
    adhocracy = Adhocracy(
        [SquadMember("alice", alice), SquadMember("bob", bob)],
        config=AdhocracyConfig(max_entries=20, summary_interval=20, execution_timeout=2),
    )

    tru_result = await asyncio.wait_for(adhocracy.invoke_async("Review"), timeout=2)
    errors = [entry for entry in tru_result.entries if entry.kind == "message" and entry.severity == "error"]

    assert tru_result.status == Status.FAILED
    assert tru_result.stop_reason == "error"
    assert len(errors) == 1
    assert "deadlock detected" in errors[0].content


@pytest.mark.asyncio
async def test_synchronous_message_is_rejected_while_sender_holds_claim() -> None:
    sender = _agent(
        "sender-executor",
        [
            _tool_use("bb_claim", "claim-1", {"topic": "risk-review"}),
            _tool_use(
                "bb_send",
                "forbidden-send",
                {"content": "should fail", "to": "reviewer", "mode": "sync", "timeout": 1.0},
            ),
            _tool_use("bb_pass", "sender-pass", {"reason": "claim recorded"}),
            _text("sender passed"),
        ],
    )
    reviewer = _agent(
        "reviewer-executor",
        [
            _tool_use("bb_pass", "reviewer-pass-1", {"reason": "no work"}),
            _text("reviewer passed"),
            _tool_use("bb_pass", "reviewer-pass-2", {"reason": "still no work"}),
            _text("reviewer passed again"),
        ],
    )
    adhocracy = Adhocracy(
        [SquadMember("sender", sender), SquadMember("reviewer", reviewer)],
        config=AdhocracyConfig(max_entries=20, summary_interval=20),
    )

    tru_result = await adhocracy.invoke_async("Review")

    assert tru_result.status == Status.COMPLETED
    assert any(entry.kind == "intent" and entry.author == "sender" for entry in tru_result.entries)
    assert not any(entry.kind == "message" and entry.content == "should fail" for entry in tru_result.entries)


@pytest.mark.asyncio
async def test_warning_message_interrupts_and_resumes_with_acknowledgement() -> None:
    member = _agent(
        "member-executor",
        [
            _tool_use(
                "bb_send",
                "warning-send",
                {"content": "Human approval required", "severity": "warning"},
            ),
            _tool_use("bb_pass", "pass-after-warning", {"reason": "approval recorded"}),
            _text("member passed"),
        ],
    )
    adhocracy = Adhocracy(
        [SquadMember("member", member)],
        config=AdhocracyConfig(max_entries=20, summary_interval=20),
    )

    interrupted = await adhocracy.invoke_async("Review")
    responses = [
        {
            "interruptResponse": {
                "interruptId": interrupted.interrupts[0].id,
                "response": "approved",
            }
        }
    ]
    resumed = await adhocracy.invoke_async(responses, session_id=interrupted.session_id)

    assert interrupted.status == Status.INTERRUPTED
    assert not any(entry.kind == "report" for entry in interrupted.entries)
    assert resumed.status == Status.COMPLETED
    assert resumed.stop_reason == "quiescence"
    assert len([entry for entry in resumed.entries if entry.kind == "message" and entry.severity == "warning"]) == 1
    acknowledgement = next(entry for entry in resumed.entries if entry.kind == "ack")
    warning = next(entry for entry in resumed.entries if entry.kind == "message")
    assert acknowledgement.ref == warning.entry_id
    assert "approved" in acknowledgement.content
