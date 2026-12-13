"""Tests for local Adhocracy notification policies."""

import asyncio

import pytest

from strands.experimental.adhocracy import InMemoryNotifier, NextCycleNotifier


@pytest.mark.asyncio
async def test_in_memory_notifier_wakes_direct_recipient_only() -> None:
    notifier = InMemoryNotifier()
    alice = asyncio.create_task(notifier.wait("session", "alice", timeout=0.1))
    bob = asyncio.create_task(notifier.wait("session", "bob", timeout=0.02))
    await asyncio.sleep(0)

    await notifier.notify("session", "alice")

    assert await alice is True
    assert await bob is False


@pytest.mark.asyncio
async def test_in_memory_notifier_broadcast_wakes_every_waiter() -> None:
    notifier = InMemoryNotifier()
    alice = asyncio.create_task(notifier.wait("session", "alice", timeout=0.1))
    bob = asyncio.create_task(notifier.wait("session", "bob", timeout=0.1))
    await asyncio.sleep(0)

    await notifier.notify("session")

    assert await alice is True
    assert await bob is True


@pytest.mark.asyncio
async def test_next_cycle_notifier_never_claims_immediate_delivery() -> None:
    notifier = NextCycleNotifier()
    await notifier.notify("session", "alice")

    assert await notifier.wait("session", "alice") is False
