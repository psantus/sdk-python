"""Run the blackboard store conformance suite against a real DynamoDB table.

Set ``ADHOCRACY_DYNAMODB_TABLE`` to a table created by ``terraform/`` (and optionally ``AWS_PROFILE`` and
``AWS_REGION``). Every item in that table is deleted before and after each test, so use a dedicated test table.
"""

import os
from collections.abc import Iterator

import boto3
import pytest

from strands.experimental.adhocracy.dynamodb import DynamoDBBlackboardStore
from tests.strands.experimental.adhocracy.store_conformance import BlackboardStoreConformance

TABLE = os.environ.get("ADHOCRACY_DYNAMODB_TABLE")

pytestmark = pytest.mark.skipif(not TABLE, reason="ADHOCRACY_DYNAMODB_TABLE is not set")


def _empty_table(client: object, table: str) -> None:
    paginator = client.get_paginator("scan")  # type: ignore[attr-defined]
    for page in paginator.paginate(TableName=table, ProjectionExpression="pk, sk", ConsistentRead=True):
        for item in page["Items"]:
            client.delete_item(TableName=table, Key={"pk": item["pk"], "sk": item["sk"]})  # type: ignore[attr-defined]


class TestRealDynamoDBBlackboardStore(BlackboardStoreConformance):
    """Apply the reusable backend contract to a real DynamoDB table."""

    @pytest.fixture
    def store(self) -> Iterator[DynamoDBBlackboardStore]:
        """Return a store over an emptied table and empty it again afterwards."""
        assert TABLE is not None
        region = os.environ.get("AWS_REGION", "us-east-1")
        client = boto3.Session().client("dynamodb", region_name=region)
        _empty_table(client, TABLE)
        yield DynamoDBBlackboardStore(TABLE, client=client)
        _empty_table(client, TABLE)
