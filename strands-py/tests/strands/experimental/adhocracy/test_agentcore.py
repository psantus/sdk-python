"""Tests for the AgentCore Runtime client helpers and the worker health endpoint."""

import boto3
import httpx
import pytest
from a2a.client import ClientConfig
from starlette.testclient import TestClient

from strands.experimental.adhocracy import AdhocracyConfig, AdhocracyWorker, InMemoryBlackboardStore, SquadIdentity
from strands.experimental.adhocracy.a2a import (
    A2AMemberCycleTransport,
    A2AMemberCycleTransportFactory,
    AdhocracyWorkerA2AServer,
)
from strands.experimental.adhocracy.agentcore import (
    SESSION_HEADER,
    SigV4HttpxAuth,
    client_config_factory,
    runtime_endpoint,
)

from .test_worker import _member

ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/adhocracy_security-AbC123"


@pytest.fixture
def boto_session(monkeypatch: pytest.MonkeyPatch) -> boto3.Session:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return boto3.Session(region_name="us-east-1")


def test_runtime_endpoint_escapes_the_arn() -> None:
    tru_url = runtime_endpoint("us-east-1", ARN)

    assert tru_url == (
        "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
        "arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A123456789012%3Aruntime%2Fadhocracy_security-AbC123/invocations"
    )


def test_runtime_endpoint_adds_qualifier() -> None:
    assert runtime_endpoint("us-east-1", ARN, "prod").endswith("/invocations?qualifier=prod")


def test_sigv4_auth_signs_the_request(boto_session: boto3.Session) -> None:
    request = httpx.Request(
        "POST", "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/x/invocations/", json={}
    )
    flow = SigV4HttpxAuth(boto_session, "us-east-1").auth_flow(request)

    signed = next(flow)

    assert signed.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "bedrock-agentcore" in signed.headers["authorization"]
    assert "x-amz-date" in signed.headers


def test_client_config_factory_sends_the_session_header(boto_session: boto3.Session) -> None:
    session_id = "0123456789abcdef0123456789abcdef0123"

    config = client_config_factory(boto_session, "us-east-1")(session_id)

    assert config.httpx_client is not None
    assert config.httpx_client.headers[SESSION_HEADER] == session_id
    assert isinstance(config.httpx_client.auth, SigV4HttpxAuth)


def test_transport_factory_builds_config_per_session() -> None:
    seen: list[str] = []

    def make(session_id: str) -> ClientConfig:
        seen.append(session_id)
        return ClientConfig()

    factory = A2AMemberCycleTransportFactory({"alice": "https://alice.test"}, client_config_factory=make)

    transport = factory({}, session_id="session-1")

    assert isinstance(transport, A2AMemberCycleTransport)
    assert seen == ["session-1"]


def test_worker_ping_reports_healthy_then_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    roster = [SquadIdentity("alice", "security specialist")]
    worker = AdhocracyWorker(
        _member("alice"), roster, store=InMemoryBlackboardStore(), config=AdhocracyConfig(cursor_mode="store")
    )
    server = AdhocracyWorkerA2AServer(worker, http_url="http://alice.test")
    client = TestClient(server.to_starlette_app())

    assert client.get("/ping").json() == {"status": "Healthy"}
    assert client.get("/.well-known/agent-card.json").status_code == 200

    monkeypatch.setattr(type(server._executor), "busy", property(lambda self: True))
    assert client.get("/ping").json() == {"status": "HealthyBusy"}
