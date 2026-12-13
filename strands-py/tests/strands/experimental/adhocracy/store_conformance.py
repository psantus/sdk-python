"""Reusable conformance tests for ``BlackboardStore`` implementations."""

import asyncio

import pytest

from strands.experimental.adhocracy import BlackboardEntry, BlackboardStore, EntryKind


class BlackboardStoreConformance:
    """Backend-neutral tests inherited by each store implementation."""

    @pytest.fixture
    def store(self) -> BlackboardStore:
        """Return a fresh backend under test."""
        raise NotImplementedError

    @staticmethod
    def entry(
        session_id: str,
        entry_id: str,
        *,
        author: str = "alice",
        kind: EntryKind = "analysis",
        to: str | None = None,
    ) -> BlackboardEntry:
        """Build an unstored entry with deterministic identity."""
        return BlackboardEntry(
            session_id=session_id,
            entry_id=entry_id,
            author=author,
            kind=kind,
            content=entry_id,
            provenance="llm",
            turn=1,
            to=to,
        )

    @pytest.mark.asyncio
    async def test_append_concurrent_total_order_without_loss(self, store: BlackboardStore) -> None:
        session_id = "concurrent"
        await store.create_session(session_id)

        async def append(index: int) -> int:
            return await store.append(session_id, self.entry(session_id, f"entry-{index}"))

        tru_sequences = await asyncio.gather(*(append(index) for index in range(100)))
        tru_entries = await store.snapshot(session_id)

        exp_sequences = list(range(1, 101))
        assert sorted(tru_sequences) == exp_sequences
        assert [entry.seq for entry in tru_entries] == exp_sequences
        assert {entry.entry_id for entry in tru_entries} == {f"entry-{index}" for index in range(100)}

    @pytest.mark.asyncio
    async def test_append_is_idempotent_by_entry_id(self, store: BlackboardStore) -> None:
        session_id = "idempotence"
        await store.create_session(session_id)
        entry = self.entry(session_id, "stable-id")

        tru_first = await store.append(session_id, entry)
        tru_second = await store.append(session_id, entry)
        tru_entries = await store.snapshot(session_id)

        assert tru_first == 1
        assert tru_second == 1
        assert len(tru_entries) == 1

    @pytest.mark.asyncio
    async def test_read_filters_direct_messages_and_advances_cursor(self, store: BlackboardStore) -> None:
        session_id = "recipients"
        await store.create_session(session_id)
        entries = [
            self.entry(session_id, "broadcast"),
            self.entry(session_id, "for-alice", to="alice"),
            self.entry(session_id, "for-bob", to="bob"),
        ]
        for entry in entries:
            await store.append(session_id, entry)

        tru_alice, cursor = await store.read(session_id, None, "alice")
        await store.append(session_id, self.entry(session_id, "later"))
        tru_later, _ = await store.read(session_id, cursor, "alice")

        assert [entry.entry_id for entry in tru_alice] == ["broadcast", "for-alice"]
        assert [entry.entry_id for entry in tru_later] == ["later"]

    @pytest.mark.asyncio
    async def test_read_resumes_from_returned_cursor(self, store: BlackboardStore) -> None:
        session_id = "resume"
        await store.create_session(session_id)
        for index in range(3):
            await store.append(session_id, self.entry(session_id, f"entry-{index}"))

        tru_first, cursor = await store.read(session_id, None, "alice", limit=2)
        tru_second, _ = await store.read(session_id, cursor, "alice", limit=2)

        assert [entry.entry_id for entry in tru_first] == ["entry-0", "entry-1"]
        assert [entry.entry_id for entry in tru_second] == ["entry-2"]

    @pytest.mark.asyncio
    async def test_committed_cursor_survives_reader_restart(self, store: BlackboardStore) -> None:
        session_id = "durable-cursor"
        await store.create_session(session_id)
        for index in range(3):
            await store.append(session_id, self.entry(session_id, f"entry-{index}"))

        _, cursor = await store.read(session_id, None, "alice", limit=2)
        await store.commit_cursor(session_id, "alice", cursor)

        restarted_cursor = await store.get_cursor(session_id, "alice")
        tru_entries, _ = await store.read(session_id, restarted_cursor, "alice")

        assert [entry.entry_id for entry in tru_entries] == ["entry-2"]

    @pytest.mark.asyncio
    async def test_claim_is_exclusive_when_capability_is_declared(self, store: BlackboardStore) -> None:
        if not store.capabilities.supports_atomic_claim:
            pytest.skip("backend does not declare atomic claims")
        session_id = "claims"
        await store.create_session(session_id)

        async def claim(author: str) -> tuple[str, bool]:
            return author, await store.claim(session_id, "portfolio-risk", author)

        tru_claims = await asyncio.gather(*(claim(f"agent-{index}") for index in range(20)))
        winners = [author for author, claimed in tru_claims if claimed]

        assert len(winners) == 1
        assert await store.claim(session_id, "portfolio-risk", winners[0]) is True
        assert await store.claim(session_id, "portfolio-risk", "late-agent") is False
