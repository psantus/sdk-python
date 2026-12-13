"""Tests for the in-memory blackboard store."""

import pytest

from strands.experimental.adhocracy import (
    BlackboardSessionExpiredError,
    BlackboardValidationError,
    InMemoryBlackboardStore,
)

from .store_conformance import BlackboardStoreConformance


class TestInMemoryBlackboardStore(BlackboardStoreConformance):
    """Apply the reusable backend contract to the in-memory implementation."""

    @pytest.fixture
    def store(self) -> InMemoryBlackboardStore:
        """Return a fresh in-memory backend."""
        return InMemoryBlackboardStore()


@pytest.mark.asyncio
async def test_commit_cursor_rejects_cursor_from_another_session() -> None:
    store = InMemoryBlackboardStore()
    await store.create_session("first")
    await store.create_session("second")
    cursor = await store.get_cursor("first", "reader")

    with pytest.raises(BlackboardValidationError, match="does not belong"):
        await store.commit_cursor("second", "reader", cursor)


@pytest.mark.asyncio
async def test_session_ttl_expires_all_data() -> None:
    store = InMemoryBlackboardStore()
    await store.create_session("expiring", ttl=1)
    store._expires_at["expiring"] = 0

    with pytest.raises(BlackboardSessionExpiredError, match="has expired"):
        await store.snapshot("expiring")
