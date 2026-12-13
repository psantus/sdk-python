"""Tests for the A2A transport and worker server, run over in-process ASGI."""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio
from a2a.client import ClientConfig

from strands import Agent
from strands.experimental.adhocracy import (
    Adhocracy,
    AdhocracyConfig,
    AdhocracyCycleMetric,
    AdhocracyWorker,
    BlackboardValidationError,
    InMemoryBlackboardStore,
    MemberCycleRequest,
    MemberCycleResult,
    SquadIdentity,
    SquadMember,
    StopDecision,
)
from strands.experimental.adhocracy.a2a import (
    A2AMemberCycleTransport,
    A2AMemberCycleTransportFactory,
    AdhocracyWorkerA2AServer,
    decode_cycle_request,
    decode_cycle_result,
    encode_cycle_request,
    encode_cycle_result,
)
from strands.multiagent.base import Status
from tests.fixtures.mocked_model_provider import MockedModelProvider

from .test_worker import _member, _text


class _HostRouter(httpx.AsyncBaseTransport):
    """Route requests to one in-process ASGI app per host name."""

    def __init__(self, apps: dict[str, Any]) -> None:
        self._transports = {host: httpx.ASGITransport(app=app) for host, app in apps.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._transports[request.url.host].handle_async_request(request)


def _placeholder(name: str) -> Agent:
    return Agent(
        name=f"{name}-placeholder",
        model=MockedModelProvider([_text("must not execute")]),
        callback_handler=None,
        context_manager=False,
    )


def _metric() -> AdhocracyCycleMetric:
    return AdhocracyCycleMetric(
        member="alice",
        turn=1,
        input_tokens=10,
        cache_read_input_tokens=0,
        cache_write_input_tokens=0,
        effective_input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        model_calls=2,
        protocol_input_tokens_estimate=3,
        roster_input_tokens_estimate=1,
        board_input_tokens_estimate=2,
        tool_schema_tokens_estimate=4,
        orchestration_input_tokens_estimate=6,
        work_input_tokens_estimate=4,
        action_kinds=("intent", "result"),
        cycle_type="work",
    )


def test_cycle_request_round_trips() -> None:
    request = MemberCycleRequest(session_id="s1", trace_id="t1")

    tru_request = decode_cycle_request(encode_cycle_request(request))

    assert tru_request == request


def test_cycle_request_with_interrupt_resume_is_rejected() -> None:
    request = MemberCycleRequest(
        session_id="s1", resume=({"interruptResponse": {"interruptId": "i", "response": "y"}},)
    )  # type: ignore[arg-type]

    with pytest.raises(BlackboardValidationError, match="interrupt resume"):
        encode_cycle_request(request)


@pytest.mark.parametrize(
    "payload",
    ["not json", "[]", '{"type": "other", "version": 1}', '{"type": "adhocracy.cycle_request", "version": 9}'],
)
def test_decode_rejects_invalid_messages(payload: str) -> None:
    with pytest.raises(BlackboardValidationError):
        decode_cycle_request(payload)


def test_decode_request_requires_session_id() -> None:
    with pytest.raises(BlackboardValidationError, match="session_id"):
        decode_cycle_request('{"type": "adhocracy.cycle_request", "version": 1, "request_id": "r"}')


def test_cycle_result_round_trips_decision_and_metric() -> None:
    result = MemberCycleResult(None, [], decision=StopDecision(True, "quiescence", "done"), cycle_metric=_metric())

    tru_result = decode_cycle_result(encode_cycle_result(result))

    assert tru_result.decision == StopDecision(True, "quiescence", "done")
    assert tru_result.cycle_metric == _metric()


def test_cycle_result_without_decision_or_metric_round_trips() -> None:
    tru_result = decode_cycle_result(encode_cycle_result(MemberCycleResult(None, [])))

    assert tru_result.decision is None
    assert tru_result.cycle_metric is None


def test_decode_result_rejects_invalid_shape() -> None:
    payload = '{"type": "adhocracy.cycle_result", "version": 1, "decision": {"bogus": 1}}'

    with pytest.raises(BlackboardValidationError, match="invalid shape"):
        decode_cycle_result(payload)


def test_transport_rejects_member_that_is_remote_and_local() -> None:
    async def handler(request: MemberCycleRequest, **kwargs: Any) -> MemberCycleResult:
        return MemberCycleResult(None, [])

    with pytest.raises(BlackboardValidationError, match="both remote and local"):
        A2AMemberCycleTransport({"alice": "http://alice.test"}, {"alice": handler})


@pytest.mark.asyncio
async def test_transport_rejects_unknown_member() -> None:
    transport = A2AMemberCycleTransport({})

    with pytest.raises(ValueError, match="no handler or A2A endpoint"):
        await transport.invoke("ghost", MemberCycleRequest(session_id="s"))


@pytest.mark.asyncio
async def test_transport_uses_local_handler_for_local_member() -> None:
    expected = MemberCycleResult(None, [], decision=StopDecision(True, "quiescence"))

    async def handler(request: MemberCycleRequest, **kwargs: Any) -> MemberCycleResult:
        return expected

    transport = A2AMemberCycleTransport({}, {"alice": handler})

    assert await transport.invoke("alice", MemberCycleRequest(session_id="s")) is expected


@pytest_asyncio.fixture
async def http_client_factory() -> AsyncIterator[Any]:
    clients: list[httpx.AsyncClient] = []

    def make(apps: dict[str, Any]) -> ClientConfig:
        client = httpx.AsyncClient(transport=_HostRouter(apps))
        clients.append(client)
        return ClientConfig(httpx_client=client)

    yield make
    for client in clients:
        await client.aclose()


@pytest.mark.asyncio
async def test_host_runs_remote_member_through_a2a(http_client_factory: Any) -> None:
    store = InMemoryBlackboardStore()
    config = AdhocracyConfig(max_entries=10, summary_interval=10, cursor_mode="store")
    roster = [SquadIdentity("remote", "remote architecture specialist")]
    worker = AdhocracyWorker(_member("remote"), roster, store=store, config=config)
    server = AdhocracyWorkerA2AServer(worker, http_url="http://remote.test")
    client_config = http_client_factory({"remote.test": server.to_starlette_app()})
    host = Adhocracy(
        [SquadMember("remote", _placeholder("remote"), mode="direct")],
        roster=roster,
        store=store,
        transport_factory=A2AMemberCycleTransportFactory({"remote": "http://remote.test"}, client_config=client_config),
        config=config,
    )

    tru_result = await host.invoke_async("Review")

    assert tru_result.status == Status.COMPLETED
    assert tru_result.stop_reason == "quiescence"
    assert [metric.member for metric in tru_result.cycle_metrics] == ["remote"]
    assert [entry.kind for entry in tru_result.entries] == ["request", "join", "intent", "result", "pass", "report"]
    assert [entry.author for entry in tru_result.entries if entry.kind == "result"] == ["remote"]
