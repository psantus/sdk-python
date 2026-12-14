# Adhocracy Bedrock scenario results

**Date:** 2026-12-12

**Status:** Tested against Amazon Bedrock in `us-east-1`, first in one process, then with members on AgentCore Runtime.

## Configuration

- AWS profile: `ml-training`
- Primary model: `us.amazon.nova-pro-v1:0`
- Comparison model: `us.amazon.ergo-1.0`
- Squad: security, performance, reliability, cost
- Reporter: ordinary Strands `Agent` with `bb_open`, `bb_status`, and `bb_report`
- Request cap: 50 model turns and 500,000 total tokens
- Member cycle: at most one blackboard write action before re-observation
- Store and notifier: in-memory implementations

The frozen scenario facts are bound to a no-argument tool in application code. The model cannot select another
scenario. Each member has one role-specific claim topic. A model-authored `result` must reference the member's winning
intent entry.

## Final measured runs

| Scenario | Status | Stop | Calls | Input | Output | Total tokens | Duration | Estimated list cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Agreement | completed | quiescence | 31 | 108,924 | 3,815 | 112,739 | 21.79 s | $0.099347 |
| Conflict | completed | quiescence | 36 | 141,618 | 5,162 | 146,780 | 84.75 s | $0.129813 |

The cost estimate comes from the SDK's `GenAIPricesEstimator` and the bundled `genai-prices` Nova Pro list price. It is
not a bill and does not include negotiated pricing or credits.

Each request was capped at 50 model turns. Across all recorded exploratory and final scenario runs, the harness made 380
model calls. The known Nova Pro list-price estimates sum to $0.751415; Ergo remained unpriced in the installed catalog.
This exceeds the initially discussed 50-call campaign target, although every individual request respected the cap and
the known list-price total remained below the $10 safety ceiling.

### Estimated input-token attribution

| Scenario | Member input | Coordination estimate | Work estimate | Coordination share |
|---|---:|---:|---:|---:|
| Agreement | 105,903 | 57,507 | 48,396 | 54.3% |
| Conflict | 138,611 | 84,106 | 54,505 | 60.7% |

The coordination estimate is a lower-bound heuristic. For each model call in a member cycle it counts the rendered
protocol instructions, squad roster, visible blackboard JSON, active-claim metadata, and `bb_*` tool schemas. The
remainder of observed effective member input is classified as work. It does not claim provider billing-level
attribution.

### Board behavior

| Scenario | Intents | Results | Comments | Passes | Summaries |
|---|---:|---:|---:|---:|---:|
| Agreement | 4 | 4 | 0 | 5 | 0 |
| Conflict | 4 | 4 | 1 | 10 | 1 |

The agreement scenario recorded no disagreement. In the conflict scenario, the final report preserved disagreement
between the single-region, latency, cost, security, and reliability positions instead of choosing a winner.

Raw observed outputs:

- `results/nova-pro-agreement.json`
- `results/nova-pro-conflict.json`

A preliminary conflict run is excluded from the table because the first harness let the model choose an enum-valued
scenario argument and it selected `agreement`. The final harness binds scenario facts to a no-argument tool in code.

## Members on AgentCore Runtime

`agentcore/run_agentcore.py` ran the conflict scenario with each of the four members on its own AgentCore Runtime
(direct code deployment, Python 3.13, arm64), deployed by `terraform/`. The host ran on a laptop and called each member
over A2A with SigV4. The runtime session id was the Adhocracy session id. All runtimes shared the DynamoDB board.

| Run | Status | Stop | Cycles | Model calls | Input tokens | Output tokens | Duration |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | failed | error | 16 | 28 | 116,304 | 3,368 | 249 s |
| 2 | completed | quiescence | 26 | 50 | 272,906 | 5,980 | 123 s |

Run 1 failed because Bedrock throttled the security member (`ThrottlingException` after 2 retries) while the
comparison harness was using the same model. The framework recorded the failure as an error entry and stopped. Run 2
ran alone and completed with 4 claim-backed results and 2 comments. Its input tokens are about twice the in-process
conflict run. Run 2's data is in `results/agentcore-conflict.json`.

What this validates: the host-driven A2A transport, SigV4 signing, runtime session routing, the `/ping` contract, and
the DynamoDB store across separate runtimes. It does not validate a push notifier or throughput under load.

## Comparison with Graph and agents-as-tools

`compare_patterns.py` runs the same two scenarios with three patterns, three times each, on Nova Pro:

- **Adhocracy**: the harness above.
- **Graph**: four specialist nodes in parallel, feeding one synthesizer node.
- **Agents-as-tools**: an orchestrator that calls the four specialists as tools, then writes the report.

All patterns use the same roles and the same frozen facts tool. A Nova Pro judge scores each final report against a
five-item yes/no rubric (`RUBRIC` in the script). Judge tokens are excluded from the cost. Costs use the Nova Pro list
price of USD 0.80 per million input tokens and USD 3.20 per million output tokens.

| Scenario | Pattern | Mean tokens | Mean cost | Mean time | Scores (3 runs) | Mean score |
|---|---|---:|---:|---:|---|---:|
| Agreement | Adhocracy | 135,419 | $0.1185 | 81 s | 5, 3, 5 | 4.3 |
| Agreement | Graph | 7,153 | $0.0094 | 20 s | 5, 5, 5 | 5.0 |
| Agreement | Agents-as-tools | 8,455 | $0.0105 | 26 s | 4, 5, 5 | 4.7 |
| Conflict | Adhocracy | 177,855 | $0.1547 | 108 s | 3, 4, 5 | 4.0 |
| Conflict | Graph | 7,008 | $0.0092 | 29 s | 5, 5, 5 | 5.0 |
| Conflict | Agents-as-tools | 7,506 | $0.0089 | 29 s | 5, 5, 5 | 5.0 |

Total pattern spend for the comparison: about USD 0.93. Raw runs, reports, and judge answers are in
`results/comparison-nova-pro.json`.

**Result:** on these tasks Adhocracy used 15 to 25 times more tokens, took 3 to 4 times longer, and scored lower and
less consistently than both alternatives.

**Limits of this result:**

- Both scenarios are one-pass reviews split into four independent roles in advance. That is the exact shape of a
  fan-out Graph, so these tasks give Adhocracy's coordination nothing to do.
- The rubric is coarse and the two alternatives already reach its ceiling. It cannot show deeper analysis.
- The judge is the same model as the writers and judges each report once.
- Three runs per cell is a small sample.

The comparison does not cover tasks whose decomposition is unknown in advance or whose subtasks depend on each other.
Those are the tasks the pattern targets, and they remain untested.

## Coupled scenario with role-private facts

The `coupled` scenario tests the case the pattern targets: each role's facts tool returns facts only that role can see,
and the correct conclusion needs facts from several roles. The EU-only rule (security) rules out TokenVault. VaultEU's
extra 40 ms (performance) breaks the 60 ms target. VaultEU's price (cost) breaks the budget. No single vendor reaches
99.99% (reliability). So the constraints cannot all be met together. The rubric checks each of these five deductions.
The judge is Ergo, a different model from the Nova Pro writers, and sees every role's private facts.

| Pattern | Mean tokens | Mean cost | Mean time | Scores (3 runs) | Mean score |
|---|---:|---:|---:|---|---:|
| Adhocracy, deterministic report | 232,986 | $0.2001 | 84 s | 2, 1, 2 | 1.7 |
| Adhocracy, board through the shared synthesizer | 138,151 | $0.1239 | 70 s | 1, 2, 2 | 1.7 |
| Graph | 7,462 | $0.0100 | 19 s | 2, 3, 3 | 2.7 |
| Agents-as-tools | 8,671 | $0.0110 | 21 s | 1, 2, 3 | 2.0 |

The deterministic Adhocracy report truncates each position, which could have hidden the deductions. The second
Adhocracy row removes that difference by sending the full board through the same synthesizer the Graph uses, with its
tokens counted. The score did not change.

No pattern made the cross-role arithmetic (25 + 40 = 65 ms, 3,500 + 5,500 = 9,000 USD) or concluded that the
constraints are jointly infeasible. Adhocracy members could read each other's results and comment, but they did not
combine facts across roles. With Nova Pro, the shared board did not produce the cross-role reasoning it is meant to
enable.

Total spend for this scenario: about USD 1.03. Raw data: `results/comparison-coupled.json` and
`results/comparison-coupled-adhocracy-synthesized.json`.

## Coupled scenario with Ergo as the writer

Earlier Ergo runs hit the 50-turn cap. They also used a 4,096-token output limit per call, which Ergo's reasoning
consumes. This run raised the output limit to 16,000 tokens, the call cap to 200, the token budget to 1.5 million, the
per-member cycle cap to 25, and the timeout to 30 minutes. All three patterns used Ergo as the writer. Nova Pro judged,
so the judge is a different model from the writers. Ergo has no list price in the installed catalog, so only tokens
are reported.

| Pattern | Mean tokens | Mean time | Scores (3 runs) | Mean score |
|---|---:|---:|---|---:|
| Adhocracy, board through the shared synthesizer | 70,201 | 134 s | 5, 5, 5 | 5.0 |
| Graph | 20,823 | 31 s | 5, 5, 5 | 5.0 |
| Agents-as-tools | 15,822 | 23 s | 5, 5, 5 | 5.0 |

With the larger limits, every Adhocracy run reached quiescence. Ergo used fewer tokens than Nova Pro on the same
pattern. Every pattern made all five cross-role deductions. The low coupled scores with Nova Pro came from the model,
not from the coordination pattern. With Ergo, the rubric is saturated and no longer separates the patterns. Adhocracy
still used 3.4 to 4.4 times more tokens and took 4 to 6 times longer for the same score. Raw data:
`results/comparison-coupled-ergo.json`.

## Conclusion

Across 36 measured runs on three scenarios and two models, Adhocracy never scored higher than a Graph or
agents-as-tools. It used 16 to 31 times more tokens with Nova Pro and 3.4 to 4.4 times more with Ergo, and it was
always slower. With Ergo, every pattern reached the maximum score on the coupled task, so the remaining question is
whether a harder task would separate them. That task has not been built.

## Early Ergo observations

A minimal Ergo call succeeded with 78 input tokens, 49 output tokens, and the exact requested response. Ergo rejects the
`temperature` field, so its model configuration omits it.

Three exploratory Adhocracy runs reached the 50-turn cap before completion:

| Trial | Total tokens | Duration | Finding |
|---|---:|---:|---|
| Initial protocol | 457,773 | 46.33 s | Members chained claims, results, comments, and passes in one invocation. |
| Completed-claim guard | 495,342 | 38.43 s | Repeated comments and model-side claim retries still consumed the budget. |
| One-write cycles | 192,054 | 39.31 s | Claims were separated, but active claim references were not explicit enough. |

Those failures drove three framework changes: completed topics cannot be reclaimed, comments are idempotent per author
and reference, and each context now contains an explicit `<active-claims>` section. Nova Pro then completed both final
scenarios. Ergo was not rerun after the final active-claim change because Nova Pro had already provided the requested
fallback comparison and the exploratory call budget had been exceeded.

No price was available for Ergo in the installed price catalog, so no cost value is asserted.

## Commands

```bash
hatch run python tests_integ/adhocracy/run_scenarios.py \
  --model nova-pro --scenario agreement \
  --profile ml-training --region us-east-1 --max-calls 50 \
  --output build/adhocracy-nova-pro-agreement.json

hatch run python tests_integ/adhocracy/run_scenarios.py \
  --model nova-pro --scenario conflict \
  --profile ml-training --region us-east-1 --max-calls 50 \
  --output build/adhocracy-nova-pro-conflict.json
```
