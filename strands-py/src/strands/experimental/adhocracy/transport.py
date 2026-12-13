"""Cloud-neutral activation transport contracts for Adhocracy member cycles."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from ...types.interrupt import InterruptResponseContent
from .runner import MemberCycleResult


@dataclass(frozen=True)
class MemberCycleRequest:
    """Serializable request to execute one cycle for a configured squad member.

    Identity is not carried here. The receiving runner is bound to its member identity by
    application configuration, so an untrusted transport cannot forge ``author``.
    """

    session_id: str
    request_id: str = field(default_factory=lambda: str(uuid4()))
    resume: tuple[InterruptResponseContent, ...] = ()
    trace_id: str | None = None


@runtime_checkable
class MemberCycleHandler(Protocol):
    """Handle one transport-neutral member cycle request."""

    async def __call__(self, request: MemberCycleRequest, **kwargs: Any) -> MemberCycleResult:
        """Execute one cycle and return its framework result."""
        ...


@runtime_checkable
class MemberCycleTransport(Protocol):
    """Invoke configured member runners locally, through A2A, or through a third-party transport."""

    async def invoke(
        self,
        member: str,
        request: MemberCycleRequest,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> MemberCycleResult:
        """Invoke one member cycle."""
        ...


@runtime_checkable
class MemberCycleTransportFactory(Protocol):
    """Build a session-scoped transport from locally available handlers."""

    def __call__(
        self,
        handlers: Mapping[str, MemberCycleHandler],
        *,
        session_id: str,
        **kwargs: Any,
    ) -> MemberCycleTransport:
        """Create a transport for one session."""
        ...


class LocalMemberCycleTransport:
    """In-process transport used by the mono-runtime Adhocracy host."""

    def __init__(self) -> None:
        """Initialize an empty member handler registry."""
        self._handlers: dict[str, MemberCycleHandler] = {}

    def register(self, member: str, handler: MemberCycleHandler) -> None:
        """Register one framework-bound member handler.

        Args:
            member: Stable squad member name.
            handler: Cycle handler already bound to that member's identity.

        Raises:
            ValueError: If a handler is already registered for the member.
        """
        if member in self._handlers:
            raise ValueError(f"member cycle handler already registered for '{member}'")
        self._handlers[member] = handler

    async def invoke(
        self,
        member: str,
        request: MemberCycleRequest,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> MemberCycleResult:
        """Invoke a local member with an optional transport deadline."""
        handler = self._handlers.get(member)
        if handler is None:
            raise ValueError(f"no member cycle handler registered for '{member}'")
        invocation = handler(request, **kwargs)
        if timeout is None:
            return await invocation

        return await asyncio.wait_for(invocation, timeout=timeout)


class LocalMemberCycleTransportFactory:
    """Create a local transport and register every available member runner."""

    def __call__(
        self,
        handlers: Mapping[str, MemberCycleHandler],
        *,
        session_id: str,
        **kwargs: Any,
    ) -> MemberCycleTransport:
        """Build one in-process transport for a session."""
        transport = LocalMemberCycleTransport()
        for member, handler in handlers.items():
            transport.register(member, handler)
        return transport
