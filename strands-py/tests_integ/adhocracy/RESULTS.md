# Adhocracy Bedrock scenario results

**Date:** 2026-12-12

**Status:** Tested locally against Amazon Bedrock in `us-east-1`. No infrastructure was deployed.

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

## Ergo observations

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
