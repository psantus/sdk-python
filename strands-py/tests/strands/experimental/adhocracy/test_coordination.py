"""Tests for claim-backed mutual adjustment between concurrent squad members."""

from typing import Any

import pytest

from strands import Agent
from strands.experimental.adhocracy import Adhocracy, AdhocracyConfig, SquadMember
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


def _competing_member(name: str) -> Agent:
    claim_id = f"{name}-claim"
    return Agent(
        name=name,
        model=MockedModelProvider(
            [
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
                _tool_use("bb_pass", f"{name}-pass", {"reason": "claim cycle complete"}),
                _text("cycle complete"),
                _tool_use("bb_pass", f"{name}-second-pass", {"reason": "no new unclaimed work"}),
                _text("second pass complete"),
            ]
        ),
        callback_handler=None,
        context_manager=False,
    )


@pytest.mark.asyncio
async def test_atomic_claim_allows_only_one_concurrent_member_to_publish_topic_result() -> None:
    adhocracy = Adhocracy(
        [
            SquadMember("alice", _competing_member("alice")),
            SquadMember("bob", _competing_member("bob")),
        ],
        config=AdhocracyConfig(max_entries=30, summary_interval=30),
    )

    tru_result = await adhocracy.invoke_async("Review the architecture")
    intents = [entry for entry in tru_result.entries if entry.kind == "intent"]
    results = [entry for entry in tru_result.entries if entry.kind == "result"]

    assert tru_result.status == Status.COMPLETED
    assert len(intents) == 1
    assert len(results) == 1
    assert results[0].author == intents[0].author
    assert results[0].ref == intents[0].entry_id
    assert results[0].content == f"security result from {intents[0].author}"


@pytest.mark.asyncio
async def test_result_without_owned_claim_is_rejected_by_framework() -> None:
    member = Agent(
        name="member",
        model=MockedModelProvider(
            [
                _tool_use(
                    "bb_post",
                    "unclaimed-result",
                    {"kind": "result", "content": "unreserved work"},
                ),
                _tool_use("bb_pass", "pass", {"reason": "result was rejected"}),
                _text("done"),
            ]
        ),
        callback_handler=None,
        context_manager=False,
    )
    adhocracy = Adhocracy(
        [SquadMember("member", member)],
        config=AdhocracyConfig(max_entries=10, summary_interval=10),
    )

    tru_result = await adhocracy.invoke_async("Review")

    assert tru_result.status == Status.COMPLETED
    assert not any(entry.kind == "result" for entry in tru_result.entries)
    assert any(entry.kind == "pass" for entry in tru_result.entries)


@pytest.mark.asyncio
async def test_completed_topic_cannot_be_claimed_again_by_previous_owner() -> None:
    member = Agent(
        name="member",
        model=MockedModelProvider(
            [
                _tool_use("bb_claim", "first-claim", {"topic": "security-review"}),
                _tool_use(
                    "bb_post",
                    "first-result",
                    {
                        "kind": "result",
                        "content": "complete",
                        "claim_ref": "claim:first-claim",
                    },
                ),
                _text("first cycle complete"),
                _tool_use("bb_claim", "second-claim", {"topic": "security-review"}),
                _tool_use("bb_pass", "pass", {"reason": "topic already completed"}),
                _text("done"),
            ]
        ),
        callback_handler=None,
        context_manager=False,
    )
    adhocracy = Adhocracy(
        [SquadMember("member", member)],
        config=AdhocracyConfig(max_entries=15, summary_interval=15),
    )

    tru_result = await adhocracy.invoke_async("Review")

    assert len([entry for entry in tru_result.entries if entry.kind == "intent"]) == 1
    assert len([entry for entry in tru_result.entries if entry.kind == "result"]) == 1
    assert tru_result.stop_reason == "quiescence"


@pytest.mark.asyncio
async def test_single_write_cycle_forces_reobservation_between_claim_result_and_pass() -> None:
    member = Agent(
        name="member",
        model=MockedModelProvider(
            [
                _tool_use("bb_claim", "claim", {"topic": "security-review"}),
                _tool_use(
                    "bb_post",
                    "result",
                    {
                        "kind": "result",
                        "content": "complete",
                        "claim_ref": "claim:claim",
                    },
                ),
                _tool_use("bb_pass", "pass", {"reason": "review complete"}),
            ]
        ),
        callback_handler=None,
        context_manager=False,
    )
    adhocracy = Adhocracy(
        [SquadMember("member", member)],
        config=AdhocracyConfig(
            max_entries=15,
            summary_interval=15,
            max_writes_per_cycle=1,
        ),
    )

    tru_result = await adhocracy.invoke_async("Review")

    assert [entry.kind for entry in tru_result.entries] == [
        "request",
        "join",
        "intent",
        "result",
        "pass",
        "report",
    ]
    assert tru_result.results["member"].execution_count == 3
    assert [metric.action_kinds for metric in tru_result.cycle_metrics] == [
        ("intent",),
        ("result",),
        ("pass",),
    ]
