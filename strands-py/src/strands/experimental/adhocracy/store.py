"""Storage contracts and in-memory backend for the experimental blackboard."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

from ._types import (
    BlackboardCapabilityError,
    BlackboardEntry,
    BlackboardSessionExpiredError,
    BlackboardValidationError,
    EntryKind,
    StoreCapabilities,
)

BlackboardCursor = str


@runtime_checkable
class BlackboardStore(Protocol):
    """Append-only storage contract for blackboard sessions.

    A cursor is opaque to callers. Implementations must order every entry in a session with a
    unique, monotonically increasing sequence and must not lose successful concurrent appends.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """Return optional store capabilities."""
        ...

    async def create_session(self, session_id: str, ttl: int | None = None, **kwargs: object) -> None:
        """Create a session if it does not exist."""
        ...

    async def append(self, session_id: str, entry: BlackboardEntry, **kwargs: object) -> int:
        """Append an entry and return its session-local sequence."""
        ...

    async def read(
        self,
        session_id: str,
        after: BlackboardCursor | None,
        reader: str,
        kinds: set[EntryKind] | None = None,
        limit: int = 100,
        **kwargs: object,
    ) -> tuple[list[BlackboardEntry], BlackboardCursor]:
        """Read entries after a cursor that are broadcast or addressed to ``reader``."""
        ...

    async def snapshot(
        self,
        session_id: str,
        reader: str | None = None,
        **kwargs: object,
    ) -> list[BlackboardEntry]:
        """Return a consistent ordered snapshot, optionally applying the standard reader filter."""
        ...

    async def get_cursor(self, session_id: str, reader: str, **kwargs: object) -> BlackboardCursor:
        """Return the durable cursor for a reader."""
        ...

    async def commit_cursor(
        self,
        session_id: str,
        reader: str,
        cursor: BlackboardCursor,
        **kwargs: object,
    ) -> None:
        """Advance a reader's durable cursor after successful processing."""
        ...

    async def claim(self, session_id: str, topic: str, author: str, **kwargs: object) -> bool:
        """Conditionally reserve a topic for one author."""
        ...


class InMemoryBlackboardStore:
    """Thread-safe in-memory blackboard backend for tests and single-process sessions."""

    def __init__(self) -> None:
        """Initialize an empty store."""
        self._lock = threading.RLock()
        self._entries: dict[str, list[BlackboardEntry]] = {}
        self._entry_sequences: dict[str, dict[str, int]] = {}
        self._cursors: dict[tuple[str, str], int] = {}
        self._claims: dict[tuple[str, str], str] = {}
        self._expires_at: dict[str, float | None] = {}
        self._expired_sessions: set[str] = set()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Return capabilities supplied by the in-memory backend."""
        return StoreCapabilities(supports_atomic_claim=True, supports_ttl=True, supports_push=False)

    async def create_session(self, session_id: str, ttl: int | None = None, **kwargs: object) -> None:
        """Create a session and optionally set its time to live.

        Args:
            session_id: Non-empty session identifier.
            ttl: Lifetime in seconds. ``None`` disables expiry.
            **kwargs: Reserved for backend-specific extensions.

        Raises:
            BlackboardValidationError: If the identifier or TTL is invalid.
        """
        if not session_id.strip():
            raise BlackboardValidationError("session_id must not be empty")
        if ttl is not None and ttl < 1:
            raise BlackboardValidationError("ttl must be at least 1 when set")
        with self._lock:
            if session_id not in self._entries:
                self._entries[session_id] = []
                self._entry_sequences[session_id] = {}
            self._expired_sessions.discard(session_id)
            if session_id not in self._expires_at or ttl is not None:
                self._expires_at[session_id] = time.monotonic() + ttl if ttl is not None else None

    async def append(self, session_id: str, entry: BlackboardEntry, **kwargs: object) -> int:
        """Append atomically, assigning one gap-free sequence per successful entry.

        Repeating an ``entry_id`` is idempotent and returns its original sequence.

        Args:
            session_id: Session to append to.
            entry: Entry whose sequence has not yet been assigned.
            **kwargs: Reserved for backend-specific extensions.

        Returns:
            Assigned sequence.

        Raises:
            BlackboardSessionExpiredError: If the session expired.
            BlackboardValidationError: If the entry does not belong to the session.
        """
        if entry.session_id != session_id:
            raise BlackboardValidationError("entry session_id does not match append session_id")
        with self._lock:
            self._require_active(session_id)
            existing = self._entry_sequences[session_id].get(entry.entry_id)
            if existing is not None:
                return existing
            sequence = len(self._entries[session_id]) + 1
            stored_entry = replace(entry, seq=sequence)
            self._entries[session_id].append(stored_entry)
            self._entry_sequences[session_id][entry.entry_id] = sequence
            return sequence

    async def read(
        self,
        session_id: str,
        after: BlackboardCursor | None,
        reader: str,
        kinds: set[EntryKind] | None = None,
        limit: int = 100,
        **kwargs: object,
    ) -> tuple[list[BlackboardEntry], BlackboardCursor]:
        """Read entries using recipient filtering and return the last scanned position.

        Invisible entries still advance the cursor. This prevents a reader from repeatedly scanning
        messages addressed to other participants.
        """
        if not reader.strip():
            raise BlackboardValidationError("reader must not be empty")
        if limit < 1:
            raise BlackboardValidationError("limit must be at least 1")
        with self._lock:
            self._require_active(session_id)
            after_sequence = self._decode_cursor(session_id, after)
            result: list[BlackboardEntry] = []
            scanned_sequence = after_sequence
            for entry in self._entries[session_id]:
                assert entry.seq is not None
                if entry.seq <= after_sequence:
                    continue
                scanned_sequence = entry.seq
                if not entry.is_visible_to(reader):
                    continue
                if kinds is not None and entry.kind not in kinds:
                    continue
                result.append(entry)
                if len(result) == limit:
                    break
            return list(result), self._encode_cursor(session_id, scanned_sequence)

    async def snapshot(
        self,
        session_id: str,
        reader: str | None = None,
        **kwargs: object,
    ) -> list[BlackboardEntry]:
        """Return an ordered point-in-time copy of a session."""
        with self._lock:
            self._require_active(session_id)
            return [entry for entry in self._entries[session_id] if entry.is_visible_to(reader)]

    async def get_cursor(self, session_id: str, reader: str, **kwargs: object) -> BlackboardCursor:
        """Return a durable reader cursor, initially positioned before the first entry."""
        if not reader.strip():
            raise BlackboardValidationError("reader must not be empty")
        with self._lock:
            self._require_active(session_id)
            sequence = self._cursors.get((session_id, reader), 0)
            return self._encode_cursor(session_id, sequence)

    async def commit_cursor(
        self,
        session_id: str,
        reader: str,
        cursor: BlackboardCursor,
        **kwargs: object,
    ) -> None:
        """Advance a durable cursor monotonically."""
        if not reader.strip():
            raise BlackboardValidationError("reader must not be empty")
        with self._lock:
            self._require_active(session_id)
            sequence = self._decode_cursor(session_id, cursor)
            latest = len(self._entries[session_id])
            if sequence > latest:
                raise BlackboardValidationError("cursor is beyond the end of the session")
            key = (session_id, reader)
            self._cursors[key] = max(self._cursors.get(key, 0), sequence)

    async def claim(self, session_id: str, topic: str, author: str, **kwargs: object) -> bool:
        """Reserve a normalized topic atomically.

        A retry by the winning author is idempotently successful. Another author receives ``False``.
        """
        if not self.capabilities.supports_atomic_claim:
            raise BlackboardCapabilityError("store does not support atomic claims")
        normalized_topic = topic.strip()
        if not normalized_topic:
            raise BlackboardValidationError("claim topic must not be empty")
        if not author.strip():
            raise BlackboardValidationError("claim author must not be empty")
        with self._lock:
            self._require_active(session_id)
            key = (session_id, normalized_topic)
            owner = self._claims.get(key)
            if owner is None:
                self._claims[key] = author
                return True
            return owner == author

    def clear(self) -> None:
        """Remove every session and cursor."""
        with self._lock:
            self._entries.clear()
            self._entry_sequences.clear()
            self._cursors.clear()
            self._claims.clear()
            self._expires_at.clear()
            self._expired_sessions.clear()

    def _require_active(self, session_id: str) -> None:
        """Ensure a session exists and has not expired. Caller holds ``_lock``."""
        if session_id in self._expired_sessions:
            raise BlackboardSessionExpiredError(f"blackboard session '{session_id}' has expired")
        if session_id not in self._entries:
            raise BlackboardValidationError(f"blackboard session '{session_id}' does not exist")
        expires_at = self._expires_at.get(session_id)
        if expires_at is None or time.monotonic() < expires_at:
            return
        self._delete_session(session_id)
        self._expired_sessions.add(session_id)
        raise BlackboardSessionExpiredError(f"blackboard session '{session_id}' has expired")

    def _delete_session(self, session_id: str) -> None:
        """Delete all session data. Caller holds ``_lock``."""
        self._entries.pop(session_id, None)
        self._entry_sequences.pop(session_id, None)
        self._expires_at.pop(session_id, None)
        for key in [key for key in self._cursors if key[0] == session_id]:
            del self._cursors[key]
        for key in [key for key in self._claims if key[0] == session_id]:
            del self._claims[key]

    @staticmethod
    def _encode_cursor(session_id: str, sequence: int) -> BlackboardCursor:
        """Encode an in-memory cursor without exposing it as a sequence contract."""
        return f"{session_id}\x00{sequence}"

    @staticmethod
    def _decode_cursor(session_id: str, cursor: BlackboardCursor | None) -> int:
        """Validate and decode an in-memory cursor."""
        if cursor is None:
            return 0
        try:
            cursor_session, raw_sequence = cursor.rsplit("\x00", 1)
            sequence = int(raw_sequence)
        except (AttributeError, TypeError, ValueError) as error:
            raise BlackboardValidationError("invalid blackboard cursor") from error
        if cursor_session != session_id or sequence < 0:
            raise BlackboardValidationError("cursor does not belong to this session")
        return sequence


def entry_sequences(entries: Sequence[BlackboardEntry]) -> list[int]:
    """Return assigned sequences, rejecting unstored entries.

    This small helper is useful to backend conformance tests.
    """
    sequences = []
    for entry in entries:
        if entry.seq is None:
            raise BlackboardValidationError("stored entry is missing a sequence")
        sequences.append(entry.seq)
    return sequences
