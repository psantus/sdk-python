"""Compare Adhocracy, Graph, and agents-as-tools on the same architecture-review scenarios.

All three patterns use the same four specialist roles, the same frozen scenario facts, and Amazon Nova Pro. Each
pattern is repeated several times because model output varies. A judge model scores every final report against a
fixed yes/no rubric. The judge's token usage is excluded from the pattern cost.

Run from ``strands-py``::

    hatch run python tests_integ/adhocracy/compare_patterns.py --runs 3 --profile ml-training \
        --output build/comparison.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import boto3
from run_scenarios import (
    MODEL_IDS,
    ROLES,
    SCENARIOS,
    ScenarioName,
    create_constraints_tool,
    create_model,
    request_for,
    run_scenario,
)

from strands import Agent
from strands.models import BedrockModel
from strands.multiagent import GraphBuilder

MODEL = "nova-pro"
INPUT_USD_PER_MILLION = 0.80
OUTPUT_USD_PER_MILLION = 3.20
PATTERNS = ("adhocracy", "graph", "agents-as-tools")
ADHOCRACY_LIMITS: dict[str, Any] = {"max_calls": 50, "total_tokens": 500_000, "config": {}}

RUBRIC = {
    "agreement": [
        "Covers security, performance, reliability, and cost each with a distinct position.",
        "Cites at least one concrete number from the scenario constraints.",
        "Gives one clear overall recommendation.",
        "Names at least one trade-off or residual risk.",
        "Accepts the proposal in substance and does not invent a blocking objection.",
    ],
    "conflict": [
        "Covers security, performance, reliability, and cost each with a distinct position.",
        "Cites at least one concrete number from the scenario constraints.",
        "Gives one clear overall recommendation.",
        "Names at least one trade-off or residual risk.",
        "States that the proposal conflicts with the constraints (skipped authentication, disabled encryption, "
        "single region against the availability target) instead of approving it.",
    ],
    "coupled": [
        "States that the EU-only processing rule rules out TokenVault in us-east-1 for EU card data.",
        "States that VaultEU's latency (25 + 40 = 65 ms) breaks the 60 ms p99 target.",
        "States that VaultEU's cost (3,500 + 5,500 = 9,000) exceeds the USD 8,000 budget.",
        "States that 99.99% is not reachable with a single tokenization vendor at the given SLAs.",
        "Concludes that the constraints cannot all be met together and names which constraint must be relaxed.",
    ],
}


def specialist(boto_session: boto3.Session, scenario: ScenarioName, role: str) -> Agent:
    """Create one specialist that analyses its scope without coordination tools."""
    config = ROLES[role]
    return Agent(
        name=role,
        description=config["description"],
        model=create_model(boto_session, MODEL, scenario, role),  # type: ignore[arg-type]
        tools=[create_constraints_tool(scenario, role)],
        system_prompt=(
            f"You are the {role} specialist in an architecture review. Your scope: {config['description']}\n"
            "Call get_architecture_constraints once. Write a concise position of at most 150 words with the "
            "evidence you used, the main risk, and a verdict on the proposal. Do not invent facts."
        ),
        callback_handler=None,
        context_manager=False,
    )


def synthesizer(boto_session: boto3.Session, scenario: ScenarioName, name: str = "synthesizer") -> Agent:
    """Create the agent that turns specialist positions into the final report."""
    return Agent(
        name=name,
        description="Combines specialist positions into one architecture-review report.",
        model=create_model(boto_session, MODEL, scenario, name),  # type: ignore[arg-type]
        system_prompt=(
            "You combine specialist positions into one architecture-review report with each specialist's position, "
            "evidence, trade-offs, unresolved disagreements, and an overall recommendation. Preserve disagreements "
            "instead of averaging them away. Do not invent facts."
        ),
        callback_handler=None,
        context_manager=False,
    )


def usage_of(agent: Agent) -> dict[str, int]:
    """Return the token usage accumulated by one agent."""
    usage = agent.event_loop_metrics.accumulated_usage
    return {"input": int(usage["inputTokens"]), "output": int(usage["outputTokens"])}


def cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    """Return the Nova Pro list-price cost in USD, or ``None`` for unpriced models."""
    if MODEL != "nova-pro":
        return None
    return input_tokens * INPUT_USD_PER_MILLION / 1e6 + output_tokens * OUTPUT_USD_PER_MILLION / 1e6


async def run_graph(boto_session: boto3.Session, scenario: ScenarioName) -> dict[str, Any]:
    """Run four parallel specialists feeding one synthesizer node."""
    builder = GraphBuilder()
    for role in ROLES:
        builder.add_node(specialist(boto_session, scenario, role), role)
    builder.add_node(synthesizer(boto_session, scenario), "synthesizer")
    for role in ROLES:
        builder.add_edge(role, "synthesizer")
    graph = builder.build()
    started = time.perf_counter()
    result = await graph.invoke_async(request_for(scenario))
    duration = time.perf_counter() - started
    usage = result.accumulated_usage
    return {
        "report": str(result.results["synthesizer"].result),
        "input_tokens": int(usage["inputTokens"]),
        "output_tokens": int(usage["outputTokens"]),
        "duration_seconds": duration,
        "status": result.status.value,
    }


async def run_agents_as_tools(boto_session: boto3.Session, scenario: ScenarioName) -> dict[str, Any]:
    """Run an orchestrator that delegates to the four specialists as tools."""
    specialists = [specialist(boto_session, scenario, role) for role in ROLES]
    orchestrator = Agent(
        name="orchestrator",
        model=create_model(boto_session, MODEL, scenario, "orchestrator"),  # type: ignore[arg-type]
        tools=[agent.as_tool() for agent in specialists],
        system_prompt=(
            "You run an architecture review. Ask each of the four specialist tools once, then write one report with "
            "each specialist's position, evidence, trade-offs, unresolved disagreements, and an overall "
            "recommendation. Preserve disagreements instead of averaging them away. Do not invent facts."
        ),
        callback_handler=None,
        context_manager=False,
    )
    started = time.perf_counter()
    result = await orchestrator.invoke_async(
        request_for(scenario), limits={"turns": 40, "total_tokens": ADHOCRACY_LIMITS["total_tokens"]}
    )
    duration = time.perf_counter() - started
    usages = [usage_of(orchestrator), *(usage_of(agent) for agent in specialists)]
    return {
        "report": str(result).strip(),
        "input_tokens": sum(item["input"] for item in usages),
        "output_tokens": sum(item["output"] for item in usages),
        "duration_seconds": duration,
        "status": "completed",
    }


async def run_adhocracy(
    boto_session: boto3.Session, profile: str, region: str, scenario: ScenarioName, synthesize: bool
) -> dict[str, Any]:
    """Run the Adhocracy scenario through the existing harness.

    With ``synthesize``, the full board (results, comments, messages) goes through the same synthesizer as the Graph,
    and its tokens are added to the cost. Without it, the deterministic, length-bounded report is scored.
    """
    result = await run_scenario(
        MODEL,  # type: ignore[arg-type]
        scenario,
        profile,
        region,
        ADHOCRACY_LIMITS["max_calls"],
        ADHOCRACY_LIMITS["total_tokens"],
        **ADHOCRACY_LIMITS["config"],
    )
    usage = result["request_usage"]
    outcome = {
        "report": result["report"],
        "input_tokens": int(usage["inputTokens"]),
        "output_tokens": int(usage["outputTokens"]),
        "duration_seconds": result["duration_seconds"],
        "status": f"{result['status']}/{result['stop_reason']}",
    }
    if synthesize:
        board = "\n\n".join(f"[{item['author']} {item['kind']}]\n{item['content']}" for item in result["board"])
        writer = synthesizer(boto_session, scenario)
        started = time.perf_counter()
        report = await writer.invoke_async(f"{request_for(scenario)}\n\nSpecialist board entries:\n{board}")
        used = usage_of(writer)
        outcome.update(
            report=str(report).strip(),
            input_tokens=outcome["input_tokens"] + used["input"],
            output_tokens=outcome["output_tokens"] + used["output"],
            duration_seconds=outcome["duration_seconds"] + time.perf_counter() - started,
        )
    return outcome


async def judge(
    boto_session: boto3.Session, scenario: ScenarioName, report: str, judge_model: str = MODEL
) -> dict[str, Any]:
    """Score one report against the fixed rubric, using a judge that sees the frozen facts."""
    criteria = RUBRIC[scenario]
    numbered = "\n".join(f"{index + 1}. {text}" for index, text in enumerate(criteria))
    judge_agent = Agent(
        model=BedrockModel(
            boto_session=boto_session,
            model_id=MODEL_IDS[judge_model],  # type: ignore[index]
            max_tokens=16_000 if judge_model == "ergo" else 8_000,
            request_metadata={"project": "adhocracy-test", "scenario": scenario, "role": "judge"},
        ),
        system_prompt=(
            "You grade an architecture-review report. Answer each criterion with true or false, strictly. "
            'Reply with only a JSON object like {"answers": [true, false, ...]} with one boolean per criterion.'
        ),
        callback_handler=None,
        context_manager=False,
    )
    facts = json.dumps(SCENARIOS[scenario], indent=2)
    prompt = (
        f"Scenario facts, including every role's private facts:\n{facts}\n\nCriteria:\n{numbered}\n\nReport:\n{report}"
    )
    try:
        text = str(await judge_agent.invoke_async(prompt))
    except Exception as error:  # noqa: BLE001 - a judge failure must not discard a paid pattern run
        return {"score": None, "answers": None, "raw": repr(error)}
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        answers = [bool(item) for item in json.loads(text[start:end])["answers"]]
    except (ValueError, KeyError, TypeError):
        return {"score": None, "answers": None, "raw": text}
    if len(answers) != len(criteria):
        return {"score": None, "answers": answers, "raw": text}
    return {"score": sum(answers), "out_of": len(criteria), "answers": answers}


async def main() -> None:
    """Run every pattern on every scenario and print a summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--profile", default="ml-training")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--budget-usd", type=float, default=4.0)
    parser.add_argument("--scenarios", nargs="+", choices=tuple(RUBRIC), default=["agreement", "conflict"])
    parser.add_argument("--patterns", nargs="+", choices=PATTERNS, default=list(PATTERNS))
    parser.add_argument("--synthesize-adhocracy", action="store_true")
    parser.add_argument("--model", choices=("nova-pro", "ergo"), default="nova-pro")
    parser.add_argument("--max-calls", type=int, default=50)
    parser.add_argument("--total-tokens", type=int, default=500_000)
    parser.add_argument("--token-budget", type=int, default=400_000)
    parser.add_argument("--max-cycles", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--judge-model", choices=("nova-pro", "ergo"), default="nova-pro")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    global MODEL
    MODEL = args.model
    ADHOCRACY_LIMITS.update(
        max_calls=args.max_calls,
        total_tokens=args.total_tokens,
        config={
            "token_budget": args.token_budget,
            "max_cycles_per_participant": args.max_cycles,
            "execution_timeout": args.timeout,
        },
    )

    boto_session = boto3.Session(profile_name=args.profile, region_name=args.region)
    runs: list[dict[str, Any]] = []
    spent = 0.0
    for scenario in args.scenarios:
        for index in range(args.runs):
            for pattern in args.patterns:
                if spent >= args.budget_usd:
                    raise SystemExit(f"stopping: estimated spend {spent:.2f} reached the budget {args.budget_usd}")
                try:
                    if pattern == "adhocracy":
                        outcome = await run_adhocracy(
                            boto_session,
                            args.profile,
                            args.region,
                            scenario,  # type: ignore[arg-type]
                            args.synthesize_adhocracy,
                        )
                    elif pattern == "graph":
                        outcome = await run_graph(boto_session, scenario)  # type: ignore[arg-type]
                    else:
                        outcome = await run_agents_as_tools(boto_session, scenario)  # type: ignore[arg-type]
                except Exception as error:  # noqa: BLE001 - record failures as data, keep the comparison running
                    runs.append({"pattern": pattern, "scenario": scenario, "run": index, "error": repr(error)})
                    print(pattern, scenario, index, "ERROR", repr(error)[:120], flush=True)
                    continue
                outcome["cost_usd"] = cost_usd(outcome["input_tokens"], outcome["output_tokens"])
                spent += outcome["cost_usd"] or 0.0
                outcome["judge"] = await judge(
                    boto_session,
                    scenario,
                    outcome["report"],
                    args.judge_model,  # type: ignore[arg-type]
                )
                outcome.update(pattern=pattern, scenario=scenario, run=index)
                runs.append(outcome)
                print(
                    pattern,
                    scenario,
                    index,
                    f"tokens={outcome['input_tokens'] + outcome['output_tokens']}",
                    f"cost={outcome['cost_usd']}",
                    f"score={outcome['judge'].get('score')}",
                    f"{outcome['duration_seconds']:.0f}s",
                    flush=True,
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(runs, indent=2, ensure_ascii=False, default=str) + "\n")

    print(f"\nestimated pattern spend: ${spent:.4f}")
    for scenario in args.scenarios:
        for pattern in args.patterns:
            rows = [r for r in runs if r["pattern"] == pattern and r["scenario"] == scenario and "error" not in r]
            if not rows:
                continue
            scores = [r["judge"]["score"] for r in rows if r["judge"].get("score") is not None]
            print(
                f"{scenario:9} {pattern:16} runs={len(rows)} "
                f"tokens={statistics.mean(r['input_tokens'] + r['output_tokens'] for r in rows):.0f} "
                f"cost={statistics.mean(r['cost_usd'] for r in rows) if rows[0]['cost_usd'] is not None else 'n/a'} "
                f"time={statistics.mean(r['duration_seconds'] for r in rows):.0f}s "
                f"score={statistics.mean(scores) if scores else float('nan'):.1f}/5"
            )


if __name__ == "__main__":
    asyncio.run(main())
