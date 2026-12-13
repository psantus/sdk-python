"""Amazon DynamoDB backend for the experimental blackboard.

This module is an optional adapter. The Adhocracy core does not import it, so the pattern stays usable with any other
``BlackboardStore`` implementation.

All data for every session lives in one table with a string partition key ``pk`` and a string sort key ``sk``:

==================  ================  =========================================================
Item                ``sk``            Attributes
==================  ================  =========================================================
Session metadata    ``META``          ``next_seq`` (last assigned sequence), ``expires_at``
Entry               ``E#<seq>``       ``seq``, ``entry_id``, ``data`` (JSON), ``expires_at``
Entry id marker     ``ID#<entry_id>`` ``seq``, ``expires_at``
Reader cursor       ``C#<reader>``    ``seq``, ``expires_at``
Topic claim         ``CL#<topic>``    ``owner``, ``expires_at``
==================  ================  =========================================================

Appends use a transaction that advances ``next_seq`` with a compare-and-set, so sequences are unique and gap-free.
Enable DynamoDB TTL on ``expires_at`` to delete expired sessions. TTL deletion is lazy, so every operation also checks
``expires_at`` itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from typing import Any

import boto3
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError

from ._types import (
    BlackboardEntry,
    BlackboardError,
    BlackboardSessionExpiredError,
    BlackboardValidationError,
    EntryKind,
    StoreCapabilities,
)
from .store import BlackboardCursor

logger = logging.getLogger(__name__)

_META = "META"
_ENTRY_PREFIX = "E#"
_ENTRY_ID_PREFIX = "ID#"
_CURSOR_PREFIX = "C#"
_CLAIM_PREFIX = "CL#"
_SEQUENCE_WIDTH = 12
_MAX_SEQUENCE = 10**_SEQUENCE_WIDTH - 1


class DynamoDBBlackboardStore:
    """Blackboard store backed by a single DynamoDB table.

    The table must already exist. Use :meth:`table_schema` for the ``create_table`` arguments, or create the
    equivalent table with infrastructure as code.
    """

    def __init__(
        self,
        table_name: str,
        *,
        client: Any | None = None,
        boto_session: boto3.Session | None = None,
        region_name: str | None = None,
        boto_client_config: BotocoreConfig | None = None,
        max_append_attempts: int = 100,
    ) -> None:
        """Initialize the store.

        Args:
            table_name: Existing DynamoDB table name.
            client: Preconfigured low-level DynamoDB client. When given, the other client arguments are ignored.
            boto_session: Boto session used to create the client.
            region_name: AWS region used to create the client.
            boto_client_config: Botocore configuration used to create the client.
            max_append_attempts: Maximum optimistic retries for one append under contention.

        Raises:
            BlackboardValidationError: If an argument is invalid.
        """
        if not table_name.strip():
            raise BlackboardValidationError("table_name must not be empty")
        if max_append_attempts < 1:
            raise BlackboardValidationError("max_append_attempts must be at least 1")
        if client is None:
            session = boto_session or boto3.Session()
            existing_user_agent = getattr(boto_client_config, "user_agent_extra", None)
            user_agent = f"{existing_user_agent} strands-agents" if existing_user_agent else "strands-agents"
            user_agent_config = BotocoreConfig(user_agent_extra=user_agent)
            config = boto_client_config.merge(user_agent_config) if boto_client_config else user_agent_config
            client = session.client("dynamodb", region_name=region_name, config=config)
        self._client: Any = client
        self._table_name = table_name
        self._max_append_attempts = max_append_attempts

    @staticmethod
    def table_schema(table_name: str) -> dict[str, Any]:
        """Return ``create_table`` arguments for a compatible on-demand table.

        Args:
            table_name: Name of the table to create.
        """
        return {
            "TableName": table_name,
            "AttributeDefinitions": [
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "S"},
            ],
            "KeySchema": [
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            "BillingMode": "PAY_PER_REQUEST",
        }

    @property
    def capabilities(self) -> StoreCapabilities:
        """Return capabilities supplied by this backend."""
        return StoreCapabilities(supports_atomic_claim=True, supports_ttl=True, supports_push=False)

    async def create_session(self, session_id: str, ttl: int | None = None, **kwargs: object) -> None:
        """Create a session if it does not exist and optionally set its time to live.

        Args:
            session_id: Non-empty session identifier.
            ttl: Lifetime in seconds. ``None`` leaves an existing expiry unchanged and creates no expiry otherwise.
            **kwargs: Reserved for backend-specific extensions.

        Raises:
            BlackboardValidationError: If the identifier or TTL is invalid.
            BlackboardSessionExpiredError: If the session exists but has expired and was not yet deleted by TTL.
        """
        if not session_id.strip():
            raise BlackboardValidationError("session_id must not be empty")
        if ttl is not None and ttl < 1:
            raise BlackboardValidationError("ttl must be at least 1 when set")
        await asyncio.to_thread(self._create_session_sync, session_id, ttl)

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
            BlackboardValidationError: If the entry does not belong to the session or the session does not exist.
            BlackboardError: If contention prevents the append from completing.
        """
        if entry.session_id != session_id:
            raise BlackboardValidationError("entry session_id does not match append session_id")
        return await asyncio.to_thread(self._append_sync, session_id, entry)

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

        Invisible entries still advance the cursor, matching the in-memory backend.
        """
        if not reader.strip():
            raise BlackboardValidationError("reader must not be empty")
        if limit < 1:
            raise BlackboardValidationError("limit must be at least 1")
        return await asyncio.to_thread(self._read_sync, session_id, after, reader, kinds, limit)

    async def snapshot(
        self,
        session_id: str,
        reader: str | None = None,
        **kwargs: object,
    ) -> list[BlackboardEntry]:
        """Return an ordered copy of a session, optionally applying the standard reader filter."""
        return await asyncio.to_thread(self._snapshot_sync, session_id, reader)

    async def get_cursor(self, session_id: str, reader: str, **kwargs: object) -> BlackboardCursor:
        """Return a durable reader cursor, initially positioned before the first entry."""
        if not reader.strip():
            raise BlackboardValidationError("reader must not be empty")
        return await asyncio.to_thread(self._get_cursor_sync, session_id, reader)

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
        await asyncio.to_thread(self._commit_cursor_sync, session_id, reader, cursor)

    async def claim(self, session_id: str, topic: str, author: str, **kwargs: object) -> bool:
        """Reserve a normalized topic atomically.

        A retry by the winning author is idempotently successful. Another author receives ``False``.
        """
        normalized_topic = topic.strip()
        if not normalized_topic:
            raise BlackboardValidationError("claim topic must not be empty")
        if not author.strip():
            raise BlackboardValidationError("claim author must not be empty")
        return await asyncio.to_thread(self._claim_sync, session_id, normalized_topic, author)

    # Synchronous implementations run in worker threads so they never block the event loop.

    def _create_session_sync(self, session_id: str, ttl: int | None) -> None:
        pk = _pk(session_id)
        expires_at = int(time.time()) + ttl if ttl is not None else None
        item: dict[str, Any] = {"pk": _s(pk), "sk": _s(_META), "next_seq": _n(0)}
        if expires_at is not None:
            item["expires_at"] = _n(expires_at)
        try:
            self._client.put_item(
                TableName=self._table_name,
                Item=item,
                ConditionExpression="attribute_not_exists(pk)",
            )
            return
        except ClientError as error:
            if _code(error) != "ConditionalCheckFailedException":
                raise
        meta = self._require_active(session_id)
        if expires_at is not None and _expires_at(meta) != expires_at:
            self._client.update_item(
                TableName=self._table_name,
                Key=_key(pk, _META),
                UpdateExpression="SET expires_at = :expires_at",
                ExpressionAttributeValues={":expires_at": _n(expires_at)},
            )

    def _append_sync(self, session_id: str, entry: BlackboardEntry) -> int:
        pk = _pk(session_id)
        for attempt in range(self._max_append_attempts):
            meta = self._require_active(session_id)
            existing = self._get_item(pk, _ENTRY_ID_PREFIX + entry.entry_id)
            if existing is not None:
                return int(existing["seq"]["N"])
            last = int(meta["next_seq"]["N"])
            sequence = last + 1
            if sequence > _MAX_SEQUENCE:
                raise BlackboardError("blackboard session sequence space is exhausted")
            expires_at = meta.get("expires_at")
            stored = _entry_with_sequence(entry, sequence)
            entry_item: dict[str, Any] = {
                "pk": _s(pk),
                "sk": _s(_entry_sort_key(sequence)),
                "seq": _n(sequence),
                "entry_id": _s(entry.entry_id),
                "data": _s(json.dumps(stored.to_dict())),
            }
            marker_item: dict[str, Any] = {
                "pk": _s(pk),
                "sk": _s(_ENTRY_ID_PREFIX + entry.entry_id),
                "seq": _n(sequence),
            }
            if expires_at is not None:
                entry_item["expires_at"] = expires_at
                marker_item["expires_at"] = expires_at
            try:
                self._client.transact_write_items(
                    TransactItems=[
                        {
                            "Update": {
                                "TableName": self._table_name,
                                "Key": _key(pk, _META),
                                "UpdateExpression": "SET next_seq = :new",
                                "ConditionExpression": "next_seq = :old",
                                "ExpressionAttributeValues": {":new": _n(sequence), ":old": _n(last)},
                            }
                        },
                        {
                            "Put": {
                                "TableName": self._table_name,
                                "Item": entry_item,
                                "ConditionExpression": "attribute_not_exists(pk)",
                            }
                        },
                        {
                            "Put": {
                                "TableName": self._table_name,
                                "Item": marker_item,
                                "ConditionExpression": "attribute_not_exists(pk)",
                            }
                        },
                    ]
                )
                return sequence
            except ClientError as error:
                if _code(error) not in {"TransactionCanceledException", "TransactionConflictException"}:
                    raise
            # Another writer won this sequence. Back off briefly with jitter, then re-read the counter.
            time.sleep(random.uniform(0, min(0.1, 0.005 * (attempt + 1))))  # noqa: S311
        raise BlackboardError(f"append to '{session_id}' did not complete after {self._max_append_attempts} attempts")

    def _read_sync(
        self,
        session_id: str,
        after: BlackboardCursor | None,
        reader: str,
        kinds: set[EntryKind] | None,
        limit: int,
    ) -> tuple[list[BlackboardEntry], BlackboardCursor]:
        self._require_active(session_id)
        after_sequence = _decode_cursor(session_id, after)
        result: list[BlackboardEntry] = []
        scanned = after_sequence
        for sequence, entry in self._query_entries(session_id, after_sequence):
            scanned = sequence
            if not entry.is_visible_to(reader):
                continue
            if kinds is not None and entry.kind not in kinds:
                continue
            result.append(entry)
            if len(result) == limit:
                break
        return result, _encode_cursor(session_id, scanned)

    def _snapshot_sync(self, session_id: str, reader: str | None) -> list[BlackboardEntry]:
        self._require_active(session_id)
        return [entry for _, entry in self._query_entries(session_id, 0) if entry.is_visible_to(reader)]

    def _get_cursor_sync(self, session_id: str, reader: str) -> BlackboardCursor:
        self._require_active(session_id)
        item = self._get_item(_pk(session_id), _CURSOR_PREFIX + reader)
        sequence = int(item["seq"]["N"]) if item is not None else 0
        return _encode_cursor(session_id, sequence)

    def _commit_cursor_sync(self, session_id: str, reader: str, cursor: BlackboardCursor) -> None:
        meta = self._require_active(session_id)
        sequence = _decode_cursor(session_id, cursor)
        if sequence > int(meta["next_seq"]["N"]):
            raise BlackboardValidationError("cursor is beyond the end of the session")
        values: dict[str, Any] = {":seq": _n(sequence)}
        update = "SET seq = :seq"
        if "expires_at" in meta:
            values[":expires_at"] = meta["expires_at"]
            update += ", expires_at = :expires_at"
        try:
            self._client.update_item(
                TableName=self._table_name,
                Key=_key(_pk(session_id), _CURSOR_PREFIX + reader),
                UpdateExpression=update,
                ConditionExpression="attribute_not_exists(seq) OR seq < :seq",
                ExpressionAttributeValues=values,
            )
        except ClientError as error:
            if _code(error) != "ConditionalCheckFailedException":
                raise

    def _claim_sync(self, session_id: str, topic: str, author: str) -> bool:
        meta = self._require_active(session_id)
        pk = _pk(session_id)
        item: dict[str, Any] = {"pk": _s(pk), "sk": _s(_CLAIM_PREFIX + topic), "owner": _s(author)}
        if "expires_at" in meta:
            item["expires_at"] = meta["expires_at"]
        try:
            self._client.put_item(
                TableName=self._table_name,
                Item=item,
                ConditionExpression="attribute_not_exists(pk)",
            )
            return True
        except ClientError as error:
            if _code(error) != "ConditionalCheckFailedException":
                raise
        owner = self._get_item(pk, _CLAIM_PREFIX + topic)
        return owner is not None and owner["owner"]["S"] == author

    def _require_active(self, session_id: str) -> dict[str, Any]:
        """Return session metadata, rejecting missing or expired sessions."""
        meta = self._get_item(_pk(session_id), _META)
        if meta is None:
            raise BlackboardValidationError(f"blackboard session '{session_id}' does not exist")
        expires_at = _expires_at(meta)
        if expires_at is not None and time.time() >= expires_at:
            raise BlackboardSessionExpiredError(f"blackboard session '{session_id}' has expired")
        return meta

    def _get_item(self, pk: str, sk: str) -> dict[str, Any] | None:
        response = self._client.get_item(TableName=self._table_name, Key=_key(pk, sk), ConsistentRead=True)
        item = response.get("Item")
        return item if isinstance(item, dict) else None

    def _query_entries(self, session_id: str, after_sequence: int) -> Any:
        """Yield ``(sequence, entry)`` pairs after a sequence, in order."""
        pk = _pk(session_id)
        kwargs: dict[str, Any] = {
            "TableName": self._table_name,
            "ConsistentRead": True,
            "KeyConditionExpression": "pk = :pk AND sk BETWEEN :low AND :high",
            "ExpressionAttributeValues": {
                ":pk": _s(pk),
                ":low": _s(_entry_sort_key(after_sequence + 1)),
                ":high": _s(_entry_sort_key(_MAX_SEQUENCE)),
            },
        }
        while True:
            response = self._client.query(**kwargs)
            for item in response.get("Items", []):
                yield int(item["seq"]["N"]), BlackboardEntry.from_dict(json.loads(item["data"]["S"]))
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                return
            kwargs["ExclusiveStartKey"] = last_key


def _entry_with_sequence(entry: BlackboardEntry, sequence: int) -> BlackboardEntry:
    return BlackboardEntry.from_dict({**entry.to_dict(), "seq": sequence})


def _pk(session_id: str) -> str:
    return f"S#{session_id}"


def _entry_sort_key(sequence: int) -> str:
    return f"{_ENTRY_PREFIX}{sequence:0{_SEQUENCE_WIDTH}d}"


def _key(pk: str, sk: str) -> dict[str, Any]:
    return {"pk": _s(pk), "sk": _s(sk)}


def _s(value: str) -> dict[str, str]:
    return {"S": value}


def _n(value: int) -> dict[str, str]:
    return {"N": str(value)}


def _code(error: ClientError) -> str:
    return str(error.response.get("Error", {}).get("Code", ""))


def _expires_at(meta: dict[str, Any]) -> int | None:
    value = meta.get("expires_at")
    return int(value["N"]) if value is not None else None


def _encode_cursor(session_id: str, sequence: int) -> BlackboardCursor:
    return f"{session_id}\x00{sequence}"


def _decode_cursor(session_id: str, cursor: BlackboardCursor | None) -> int:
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
