"""Tests for remote proxy squad members."""

from collections.abc import AsyncIterator
from typing import Any

import pytest

from strands.agent import AgentResult
from strands.agent.a2a_agent import A2AAgent
from strands.experimental.adhocracy import Adhocracy, AdhocracyConfig, SquadMember
from strands.multiagent.base import Status
from strands.telemetry import EventLoopMetrics


@pytest.mark.asyncio
async def test_a2a_agent_participates_in_proxy_mode_without_invocation_state_transport() -> None:
    remote = A2AAgent(endpoint="http://unused.invalid", name="remote")
    responses = ["remote analysis", ""]

    async def stream_async(prompt: Any = None, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        content = responses.pop(0)
        yield {
            "result": AgentResult(
                stop_reason="end_turn",
                message={"role": "assistant", "content": [{"text": content}] if content else []},
                metrics=EventLoopMetrics(),
                state={},
            )
        }

    remote.stream_async = stream_async  # type: ignore[method-assign]
    adhocracy = Adhocracy(
        [SquadMember("remote", remote, mode="proxy")],
        config=AdhocracyConfig(max_entries=10, summary_interval=10),
    )

    tru_result = await adhocracy.invoke_async("Review")

    assert tru_result.status == Status.COMPLETED
    assert [entry.kind for entry in tru_result.entries] == ["request", "join", "analysis", "pass", "report"]
    analysis = next(entry for entry in tru_result.entries if entry.kind == "analysis")
    assert analysis.author == "remote"
    assert analysis.content == "remote analysis"
