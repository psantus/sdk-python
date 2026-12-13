"""Run one Adhocracy session whose four members live on AgentCore Runtime.

The host runs on this machine. Each member cycle is an A2A call to that member's runtime, and every runtime reads and
writes the shared DynamoDB board. Deploy first with ``../terraform`` and run from ``strands-py``::

    hatch run python tests_integ/adhocracy/agentcore/run_agentcore.py --scenario conflict \
        --output tests_integ/adhocracy/results/agentcore-conflict.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import boto3  # noqa: E402
from run_scenarios import ROLES, build_config, request_for  # noqa: E402

from strands.agent.a2a_agent import A2AAgent
from strands.experimental.adhocracy import Adhocracy, SquadIdentity, SquadMember
from strands.experimental.adhocracy.a2a import A2AMemberCycleTransportFactory
from strands.experimental.adhocracy.agentcore import client_config_factory, runtime_endpoint
from strands.experimental.adhocracy.dynamodb import DynamoDBBlackboardStore

TERRAFORM_DIR = Path(__file__).resolve().parent.parent / "terraform"


def terraform_output(name: str) -> Any:
    """Read one Terraform output as JSON."""
    raw = subprocess.run(  # noqa: S603
        ["terraform", "output", "-json", name], cwd=TERRAFORM_DIR, check=True, capture_output=True, text=True
    )
    return json.loads(raw.stdout)


async def main() -> None:
    """Run the session and print the measured result."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("agreement", "conflict"), default="conflict")
    parser.add_argument("--profile", default="ml-training")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    boto_session = boto3.Session(profile_name=args.profile, region_name=args.region)
    arns: dict[str, str] = terraform_output("runtime_arns")
    endpoints = {role: runtime_endpoint(args.region, arn) for role, arn in arns.items()}
    store = DynamoDBBlackboardStore(terraform_output("table_name"), boto_session=boto_session, region_name=args.region)
    config = build_config(cursor_mode="store")
    roster = [SquadIdentity(name, item["description"]) for name, item in ROLES.items()]
    members = [
        SquadMember(role, A2AAgent(endpoints[role], name=role), mode="direct", description=ROLES[role]["description"])
        for role in ROLES
    ]
    host = Adhocracy(
        members,
        roster=roster,
        store=store,
        transport_factory=A2AMemberCycleTransportFactory(
            endpoints, client_config_factory=client_config_factory(boto_session, args.region)
        ),
        config=config,
    )

    started = time.perf_counter()
    result = await host.invoke_async(request_for(args.scenario))
    duration = time.perf_counter() - started

    report = next((entry for entry in reversed(result.entries) if entry.kind == "report"), None)
    summary = {
        "scenario": args.scenario,
        "session_id": result.session_id,
        "status": result.status.value,
        "stop_reason": result.stop_reason,
        "duration_seconds": duration,
        "entries_by_kind": dict(sorted(Counter(entry.kind for entry in result.entries).items())),
        "cycles": len(result.cycle_metrics),
        "input_tokens": sum(metric.input_tokens for metric in result.cycle_metrics),
        "output_tokens": sum(metric.output_tokens for metric in result.cycle_metrics),
        "model_calls": sum(metric.model_calls for metric in result.cycle_metrics),
        "cycle_metrics": [asdict(metric) for metric in result.cycle_metrics],
        "report": report.content if report else None,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "cycle_metrics"}, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
