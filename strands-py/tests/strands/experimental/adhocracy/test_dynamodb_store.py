"""Tests for the DynamoDB blackboard store, run against moto."""

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import boto3
import pytest
from moto import mock_aws

from strands.experimental.adhocracy import BlackboardError, BlackboardSessionExpiredError, BlackboardValidationError
from strands.experimental.adhocracy.dynamodb import DynamoDBBlackboardStore

from .store_conformance import BlackboardStoreConformance

TABLE = "adhocracy-test"


class _SerializedClient:
    """Serialize calls to a moto client.

    Moto's in-process backend is not thread-safe: concurrent transactions can raise
    ``RuntimeError: dictionary changed size during iteration``. Real DynamoDB is safe, so this wrapper only
    compensates for the test double. Optimistic-concurrency behavior is still exercised because every call
    interleaves between threads.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Callable[..., Any]:
        method = getattr(self._client, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return method(*args, **kwargs)

        return call


@pytest.fixture
def dynamodb_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[object]:
    """Return a moto-backed DynamoDB client with the blackboard table created."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        client.create_table(**DynamoDBBlackboardStore.table_schema(TABLE))
        yield _SerializedClient(client)


class TestDynamoDBBlackboardStore(BlackboardStoreConformance):
    """Apply the reusable backend contract to the DynamoDB implementation."""

    @pytest.fixture
    def store(self, dynamodb_client: object) -> DynamoDBBlackboardStore:
        """Return a store over a fresh table."""
        return DynamoDBBlackboardStore(TABLE, client=dynamodb_client)


@pytest.mark.asyncio
async def test_commit_cursor_rejects_cursor_from_another_session(dynamodb_client: object) -> None:
    store = DynamoDBBlackboardStore(TABLE, client=dynamodb_client)
    await store.create_session("first")
    await store.create_session("second")
    cursor = await store.get_cursor("first", "reader")

    with pytest.raises(BlackboardValidationError, match="does not belong"):
        await store.commit_cursor("second", "reader", cursor)


@pytest.mark.asyncio
async def test_unknown_session_is_rejected(dynamodb_client: object) -> None:
    store = DynamoDBBlackboardStore(TABLE, client=dynamodb_client)

    with pytest.raises(BlackboardValidationError, match="does not exist"):
        await store.snapshot("missing")


@pytest.mark.asyncio
async def test_expired_session_is_rejected_before_ttl_deletion(dynamodb_client: object) -> None:
    store = DynamoDBBlackboardStore(TABLE, client=dynamodb_client)
    await store.create_session("expiring", ttl=1)
    time.sleep(1.1)

    with pytest.raises(BlackboardSessionExpiredError, match="has expired"):
        await store.snapshot("expiring")


@pytest.mark.asyncio
async def test_items_carry_session_expiry_for_dynamodb_ttl(dynamodb_client: object) -> None:
    store = DynamoDBBlackboardStore(TABLE, client=dynamodb_client)
    await store.create_session("ttl", ttl=3600)
    await store.append("ttl", BlackboardStoreConformance.entry("ttl", "e1"))
    await store.claim("ttl", "topic", "alice")
    await store.commit_cursor("ttl", "alice", await store.get_cursor("ttl", "alice"))

    items = dynamodb_client.scan(TableName=TABLE)["Items"]  # type: ignore[attr-defined]

    assert len(items) == 5
    assert all("expires_at" in item for item in items)


@pytest.mark.asyncio
async def test_commit_cursor_rejects_cursor_beyond_end(dynamodb_client: object) -> None:
    store = DynamoDBBlackboardStore(TABLE, client=dynamodb_client)
    await store.create_session("short")

    with pytest.raises(BlackboardValidationError, match="beyond the end"):
        await store.commit_cursor("short", "alice", "short\x005")


@pytest.mark.asyncio
async def test_append_gives_up_after_configured_attempts(dynamodb_client: object) -> None:
    store = DynamoDBBlackboardStore(TABLE, client=dynamodb_client, max_append_attempts=1)
    await store.create_session("busy")
    # Simulate a competing writer that always advances the counter between our read and our write.
    original = store._get_item

    def advance_counter(pk: str, sk: str) -> object:
        item = original(pk, sk)
        if sk.startswith("ID#"):
            dynamodb_client.update_item(  # type: ignore[attr-defined]
                TableName=TABLE,
                Key={"pk": {"S": pk}, "sk": {"S": "META"}},
                UpdateExpression="ADD next_seq :one",
                ExpressionAttributeValues={":one": {"N": "1"}},
            )
        return item

    store._get_item = advance_counter  # type: ignore[method-assign]

    with pytest.raises(BlackboardError, match="did not complete"):
        await store.append("busy", BlackboardStoreConformance.entry("busy", "e1"))


def test_constructor_validates_arguments() -> None:
    with pytest.raises(BlackboardValidationError, match="table_name"):
        DynamoDBBlackboardStore(" ", client=object())
    with pytest.raises(BlackboardValidationError, match="max_append_attempts"):
        DynamoDBBlackboardStore("t", client=object(), max_append_attempts=0)
