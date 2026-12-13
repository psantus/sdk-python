"""Entry point of one Adhocracy squad member running on AgentCore Runtime.

Configuration comes from environment variables set by Terraform:

* ``MEMBER_ROLE``: role name from ``run_scenarios.ROLES``.
* ``SCENARIO``: ``agreement`` or ``conflict``.
* ``BOARD_TABLE``: DynamoDB table of the shared blackboard.
* ``AWS_REGION``: region of the table and the model.
"""

import os

import boto3
from run_scenarios import ROLES, build_config, create_member

from strands.experimental.adhocracy import AdhocracyWorker, SquadIdentity
from strands.experimental.adhocracy.a2a import AdhocracyWorkerA2AServer
from strands.experimental.adhocracy.dynamodb import DynamoDBBlackboardStore

PORT = 9000


def main() -> None:
    """Build the worker for this runtime's role and serve it over A2A."""
    role = os.environ["MEMBER_ROLE"]
    scenario = os.environ["SCENARIO"]
    region = os.environ.get("AWS_REGION") or os.environ["AWS_DEFAULT_REGION"]
    boto_session = boto3.Session(region_name=region)
    roster = [SquadIdentity(name, config["description"]) for name, config in ROLES.items()]
    store = DynamoDBBlackboardStore(os.environ["BOARD_TABLE"], boto_session=boto_session, region_name=region)
    worker = AdhocracyWorker(
        create_member(boto_session, "nova-pro", scenario, role),  # type: ignore[arg-type]
        roster,
        store=store,
        config=build_config(cursor_mode="store"),
    )
    AdhocracyWorkerA2AServer(worker, host="0.0.0.0", port=PORT).serve(log_level="info")  # noqa: S104


if __name__ == "__main__":
    main()
