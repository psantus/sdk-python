"""A2A transport and server for running Adhocracy squad members in separate runtimes.

The host keeps scheduling member cycles. For a member hosted elsewhere, the host sends a small JSON request over A2A
and the remote :class:`AdhocracyWorker` runs the same cycle logic as a local member. The worker reads and writes the
shared :class:`BlackboardStore` itself, so board contents never travel through A2A.

This module needs the ``a2a`` extra of ``strands-agents`` and is not imported by the package.

Security: the request carries only a session id. The worker author identity comes from the worker's own configuration,
never from the request. Anyone who can reach the endpoint can still trigger a cycle for a session id, so protect the
endpoint with the authentication of your hosting platform and pass a configured client through ``client_config``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any
from urllib.parse import urlparse

import uvicorn
from a2a.client import ClientConfig
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from a2a.utils import new_agent_text_message
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ...agent.a2a_agent import A2AAgent
from ._types import AdhocracyCycleMetric, BlackboardValidationError, StopDecision
from .runner import MemberCycleResult
from .transport import MemberCycleHandler, MemberCycleRequest, MemberCycleTransport
from .worker import AdhocracyWorker

logger = logging.getLogger(__name__)

_REQUEST_TYPE = "adhocracy.cycle_request"
_RESULT_TYPE = "adhocracy.cycle_result"
_WIRE_VERSION = 1


def encode_cycle_request(request: MemberCycleRequest) -> str:
    """Serialize a cycle request for A2A.

    Args:
        request: Request to send.

    Raises:
        BlackboardValidationError: If the request carries interrupt responses, which cannot cross A2A yet.
    """
    if request.resume:
        raise BlackboardValidationError("interrupt resume is not supported over the A2A transport")
    return json.dumps(
        {
            "type": _REQUEST_TYPE,
            "version": _WIRE_VERSION,
            "session_id": request.session_id,
            "request_id": request.request_id,
            "trace_id": request.trace_id,
        }
    )


def decode_cycle_request(payload: str) -> MemberCycleRequest:
    """Parse and validate a serialized cycle request.

    Args:
        payload: JSON text received over A2A.

    Raises:
        BlackboardValidationError: If the payload is not a valid cycle request.
    """
    data = _load(payload, _REQUEST_TYPE)
    session_id = data.get("session_id")
    request_id = data.get("request_id")
    trace_id = data.get("trace_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise BlackboardValidationError("cycle request has no session_id")
    if not isinstance(request_id, str) or not request_id:
        raise BlackboardValidationError("cycle request has no request_id")
    if trace_id is not None and not isinstance(trace_id, str):
        raise BlackboardValidationError("cycle request trace_id must be a string")
    return MemberCycleRequest(session_id=session_id, request_id=request_id, trace_id=trace_id)


def encode_cycle_result(result: MemberCycleResult) -> str:
    """Serialize the parts of a cycle result that the host needs.

    The agent result and node result stay in the worker runtime. The host receives the stop decision and the cycle
    metric, which carries the token usage.
    """
    return json.dumps(
        {
            "type": _RESULT_TYPE,
            "version": _WIRE_VERSION,
            "decision": asdict(result.decision) if result.decision is not None else None,
            "cycle_metric": asdict(result.cycle_metric) if result.cycle_metric is not None else None,
        }
    )


def decode_cycle_result(payload: str) -> MemberCycleResult:
    """Parse a serialized cycle result.

    Args:
        payload: JSON text received over A2A.

    Raises:
        BlackboardValidationError: If the payload is not a valid cycle result.
    """
    data = _load(payload, _RESULT_TYPE)
    try:
        decision_data = data.get("decision")
        metric_data = data.get("cycle_metric")
        decision = StopDecision(**decision_data) if decision_data is not None else None
        metric = None
        if metric_data is not None:
            metric = AdhocracyCycleMetric(**{**metric_data, "action_kinds": tuple(metric_data["action_kinds"])})
    except (TypeError, KeyError) as error:
        raise BlackboardValidationError("cycle result has an invalid shape") from error
    return MemberCycleResult(None, [], decision=decision, cycle_metric=metric)


def _load(payload: str, expected_type: str) -> dict[str, Any]:
    try:
        data = json.loads(payload)
    except (TypeError, ValueError) as error:
        raise BlackboardValidationError(f"expected a JSON {expected_type} message") from error
    if not isinstance(data, dict) or data.get("type") != expected_type:
        raise BlackboardValidationError(f"expected a JSON {expected_type} message")
    if data.get("version") != _WIRE_VERSION:
        raise BlackboardValidationError(f"unsupported {expected_type} version: {data.get('version')!r}")
    return data


class _EndpointA2AAgent(A2AAgent):
    """A2A client that always sends to the configured endpoint, not to the URL advertised in the agent card.

    A worker behind a proxy or a managed runtime cannot always know its own public URL, so its card may advertise a
    different address than the one the host used to reach it.
    """

    async def get_agent_card(self) -> AgentCard:
        card = await super().get_agent_card()
        if card.url != self.endpoint:
            card = card.model_copy(update={"url": self.endpoint})
            self._agent_card = card
        return card


class A2AMemberCycleTransport:
    """Invoke member cycles through A2A, falling back to local handlers for members hosted by this process."""

    def __init__(
        self,
        endpoints: Mapping[str, str],
        handlers: Mapping[str, MemberCycleHandler] | None = None,
        *,
        client_config: ClientConfig | None = None,
        timeout: int = 300,
    ) -> None:
        """Initialize the transport.

        Args:
            endpoints: A2A base URL for each remotely hosted member name.
            handlers: Cycle handlers for members that run in this process.
            client_config: A2A client configuration, for authentication and transport settings.
            timeout: HTTP timeout in seconds for clients this transport creates.

        Raises:
            BlackboardValidationError: If a member is both remote and local.
        """
        handlers = handlers or {}
        overlap = sorted(set(endpoints) & set(handlers))
        if overlap:
            raise BlackboardValidationError(f"members configured as both remote and local: {overlap}")
        self._handlers = dict(handlers)
        self._clients = {
            member: _EndpointA2AAgent(endpoint, name=member, client_config=client_config, timeout=timeout)
            for member, endpoint in endpoints.items()
        }

    async def invoke(
        self,
        member: str,
        request: MemberCycleRequest,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> MemberCycleResult:
        """Run one member cycle locally or on the member's A2A endpoint.

        Args:
            member: Squad member name.
            request: Cycle request.
            timeout: Optional deadline in seconds for the whole cycle.
            **kwargs: Passed to local handlers.

        Raises:
            ValueError: If the member has neither a local handler nor an endpoint.
            BlackboardValidationError: If the remote response is invalid.
        """
        handler = self._handlers.get(member)
        if handler is not None:
            invocation = handler(request, **kwargs)
            return await (invocation if timeout is None else asyncio.wait_for(invocation, timeout=timeout))
        client = self._clients.get(member)
        if client is None:
            raise ValueError(f"no handler or A2A endpoint configured for member '{member}'")
        payload = encode_cycle_request(request)
        remote = client.invoke_async(payload)
        agent_result = await (remote if timeout is None else asyncio.wait_for(remote, timeout=timeout))
        return decode_cycle_result(str(agent_result))


class A2AMemberCycleTransportFactory:
    """Build :class:`A2AMemberCycleTransport` instances for ``Adhocracy(transport_factory=...)``."""

    def __init__(
        self,
        endpoints: Mapping[str, str],
        *,
        client_config: ClientConfig | None = None,
        client_config_factory: Callable[[str], ClientConfig] | None = None,
        timeout: int = 300,
    ) -> None:
        """Initialize the factory.

        Args:
            endpoints: A2A base URL for each remotely hosted member name.
            client_config: A2A client configuration, for authentication and transport settings.
            client_config_factory: Builds a client configuration from the session id, for platforms that need
                per-session request headers. Takes precedence over ``client_config``.
            timeout: HTTP timeout in seconds for clients the transports create.
        """
        self._endpoints = dict(endpoints)
        self._client_config = client_config
        self._client_config_factory = client_config_factory
        self._timeout = timeout

    def __call__(
        self,
        handlers: Mapping[str, MemberCycleHandler],
        *,
        session_id: str,
        **kwargs: Any,
    ) -> MemberCycleTransport:
        """Create a transport for one session."""
        client_config = self._client_config_factory(session_id) if self._client_config_factory else self._client_config
        return A2AMemberCycleTransport(
            self._endpoints,
            handlers,
            client_config=client_config,
            timeout=self._timeout,
        )


class _WorkerExecutor(AgentExecutor):
    """A2A executor that runs one Adhocracy member cycle per message."""

    def __init__(self, worker: AdhocracyWorker) -> None:
        self._worker = worker
        # One cycle at a time: the worker keeps per-session state in memory.
        self._lock = asyncio.Lock()

    @property
    def busy(self) -> bool:
        """Return whether a cycle is running."""
        return self._lock.locked()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        request = decode_cycle_request(context.get_user_input())
        async with self._lock:
            result = await self._worker.run_cycle(request)
        await event_queue.enqueue_event(new_agent_text_message(encode_cycle_result(result)))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Adhocracy member cycles cannot be cancelled over A2A")


class AdhocracyWorkerA2AServer:
    """Expose an :class:`AdhocracyWorker` as an A2A agent."""

    def __init__(
        self,
        worker: AdhocracyWorker,
        *,
        host: str = "127.0.0.1",
        port: int = 9000,
        http_url: str | None = None,
        version: str = "0.0.1",
    ) -> None:
        """Initialize the server.

        Args:
            worker: Worker bound to exactly one squad member.
            host: Bind address.
            port: Bind port.
            http_url: Public URL advertised in the agent card. Defaults to ``http://host:port/``.
            version: Version advertised in the agent card.
        """
        self.worker = worker
        self.host = host
        self.port = port
        self.http_url = (http_url or f"http://{host}:{port}").rstrip("/") + "/"
        self.version = version
        self._executor = _WorkerExecutor(worker)
        self.request_handler = DefaultRequestHandler(
            agent_executor=self._executor,
            task_store=InMemoryTaskStore(),
        )

    @property
    def public_agent_card(self) -> AgentCard:
        """Return the agent card describing this member."""
        member = self.worker.member
        return AgentCard(
            name=member.name,
            description=member.description or f"Adhocracy squad member {member.name}",
            url=self.http_url,
            version=self.version,
            skills=[
                AgentSkill(
                    id="adhocracy-member-cycle",
                    name="adhocracy-member-cycle",
                    description="Run one blackboard cycle for this squad member.",
                    tags=["adhocracy"],
                )
            ],
            default_input_modes=["text"],
            default_output_modes=["text"],
            capabilities=AgentCapabilities(streaming=True),
        )

    def to_starlette_app(self) -> Starlette:
        """Build the ASGI application, mounted under the path of ``http_url`` when it has one."""
        a2a_app = A2AStarletteApplication(agent_card=self.public_agent_card, http_handler=self.request_handler).build()
        a2a_app.routes.append(Route("/ping", self._ping))
        mount_path = urlparse(self.http_url).path.rstrip("/")
        if not mount_path:
            return a2a_app
        parent = Starlette()
        parent.mount(mount_path, a2a_app)
        return parent

    async def _ping(self, request: Request) -> JSONResponse:
        """Report health. ``HealthyBusy`` keeps a managed runtime session alive while a cycle runs."""
        return JSONResponse({"status": "HealthyBusy" if self._executor.busy else "Healthy"})

    def serve(self, **kwargs: Any) -> None:
        """Serve the worker with uvicorn until interrupted."""
        uvicorn.run(self.to_starlette_app(), host=self.host, port=self.port, **kwargs)
