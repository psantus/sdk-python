"""Notification interfaces for waking blackboard participants."""

from __future__ import annotations

import asyncio
from typing import Protocol, runtime_checkable


@runtime_checkable
class Notifier(Protocol):
    """Wake-up transport independent from blackboard persistence."""

    async def notify(self, session_id: str, recipient: str | None = None, **kwargs: object) -> None:
        """Notify one participant, or every participant when ``recipient`` is ``None``."""
        ...

    async def wait(
        self,
        session_id: str,
        recipient: str,
        timeout: float | None = None,
        **kwargs: object,
    ) -> bool:
        """Wait for a notification and return whether one arrived before timeout."""
        ...


class NextCycleNotifier:
    """Default notifier that relies on the host's next scheduled polling cycle."""

    async def notify(self, session_id: str, recipient: str | None = None, **kwargs: object) -> None:
        """Record no infrastructure-level notification."""

    async def wait(
        self,
        session_id: str,
        recipient: str,
        timeout: float | None = None,
        **kwargs: object,
    ) -> bool:
        """Yield to the event loop without claiming an immediate notification."""
        await asyncio.sleep(timeout or 0)
        return False


class InMemoryNotifier:
    """Immediate in-process notifier for local event-driven activation."""

    def __init__(self) -> None:
        """Initialize notification generations and their condition variable."""
        self._condition = asyncio.Condition()
        self._broadcast_versions: dict[str, int] = {}
        self._recipient_versions: dict[tuple[str, str], int] = {}

    async def notify(self, session_id: str, recipient: str | None = None, **kwargs: object) -> None:
        """Advance a notification generation and wake current waiters."""
        async with self._condition:
            if recipient is None:
                self._broadcast_versions[session_id] = self._broadcast_versions.get(session_id, 0) + 1
            else:
                key = (session_id, recipient)
                self._recipient_versions[key] = self._recipient_versions.get(key, 0) + 1
            self._condition.notify_all()

    async def wait(
        self,
        session_id: str,
        recipient: str,
        timeout: float | None = None,
        **kwargs: object,
    ) -> bool:
        """Wait until the direct or broadcast generation changes."""
        key = (session_id, recipient)
        async with self._condition:
            broadcast_version = self._broadcast_versions.get(session_id, 0)
            recipient_version = self._recipient_versions.get(key, 0)

            def changed() -> bool:
                return (
                    self._broadcast_versions.get(session_id, 0) != broadcast_version
                    or self._recipient_versions.get(key, 0) != recipient_version
                )

            if timeout is None:
                await self._condition.wait_for(changed)
                return True
            try:
                await asyncio.wait_for(self._condition.wait_for(changed), timeout=timeout)
            except asyncio.TimeoutError:
                return False
            return True
