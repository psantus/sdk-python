"""Tests for cloud-neutral member cycle transports."""

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from strands import Agent
from strands.experimental.adhocracy import (
    Adhocracy,
    AdhocracyConfig,
    LocalMemberCycleTransport,
    MemberCycleHandler,
    MemberCycleRequest,
    MemberCycleResult,
    MemberCycleTransport,
    SquadMember,
)
from strands.types.content import Message
from tests.fixtures.mocked_model_provider import MockedModelProvider


@pytest.mark.asyncio
async def test_local_transport_routes_request_and_enforces_timeout() -> None:
    transport = LocalMemberCycleTransport()
    seen: list[MemberCycleRequest] = []

    async def handler(request: MemberCycleRequest, **kwargs: Any) -> MemberCycleResult:
        seen.append(request)
        return MemberCycleResult(None, [])

    async def slow_handler(request: MemberCycleRequest, **kwargs: Any) -> MemberCycleResult:
        await asyncio.sleep(0.1)
        return MemberCycleResult(None, [])

    transport.register("fast", handler)
    transport.register("slow", slow_handler)
    request = MemberCycleRequest(session_id="session", request_id="request")

    tru_result = await transport.invoke("fast", request)

    assert tru_result == MemberCycleResult(None, [])
    assert seen == [request]
    with pytest.raises(asyncio.TimeoutError):
        await transport.invoke("slow", request, timeout=0.001)
    with pytest.raises(ValueError, match="no member cycle handler"):
        await transport.invoke("missing", request)


class RecordingTransportFactory:
    """Third-party-style factory that decorates the built-in local transport."""

    def __init__(self) -> None:
        self.invocations: list[tuple[str, MemberCycleRequest]] = []

    def __call__(
        self,
        handlers: Mapping[str, MemberCycleHandler],
        *,
        session_id: str,
        **kwargs: Any,
    ) -> MemberCycleTransport:
        local = LocalMemberCycleTransport()
        for member, handler in handlers.items():
            local.register(member, handler)
        factory = self

        class RecordingTransport:
            async def invoke(
                self,
                member: str,
                request: MemberCycleRequest,
                *,
                timeout: float | None = None,
                **kwargs: Any,
            ) -> MemberCycleResult:
                factory.invocations.append((member, request))
                return await local.invoke(member, request, timeout=timeout, **kwargs)

        return RecordingTransport()


def _pass_responses() -> list[Message]:
    return [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "name": "bb_pass",
                        "toolUseId": "pass",
                        "input": {"reason": "done"},
                    }
                }
            ],
        },
        {"role": "assistant", "content": [{"text": "complete"}]},
    ]


@pytest.mark.asyncio
async def test_adhocracy_uses_injected_transport_factory_for_member_cycles() -> None:
    factory = RecordingTransportFactory()
    agent = Agent(
        name="member",
        model=MockedModelProvider(_pass_responses()),
        callback_handler=None,
        context_manager=False,
    )
    adhocracy = Adhocracy(
        [SquadMember("member", agent)],
        transport_factory=factory,
        config=AdhocracyConfig(max_entries=10, summary_interval=10),
    )

    tru_result = await adhocracy.invoke_async("Review")

    assert tru_result.stop_reason == "quiescence"
    assert len(factory.invocations) == 1
    member, request = factory.invocations[0]
    assert member == "member"
    assert request.session_id == tru_result.session_id
