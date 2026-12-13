# Adhocracy: Blackboard Coordination for Multi-Agent Squads

**Status**: Proposed, experimental implementation

**Date**: 2026-12-12

**Issue**: TBD. No issue or pull request has been opened.

**Scope**: Python SDK first, under `strands.experimental`.

## Overview

Add an `Adhocracy` multi-agent pattern backed by an append-only blackboard. A squad of peers observes shared entries,
chooses its own work, reserves topics with atomic claims, comments on other members' work, and exchanges direct or
broadcast messages. The host schedules independent loops but does not assign work, choose who speaks, or resolve a
disagreement. A restricted reporter opens the session, observes deterministic status, and returns the final report.

The public name describes the coordination model: a minimal-protocol adhocracy based on mutual adjustment. `SquadMember`
describes one peer. Blackboard names remain on the storage and entry types because the blackboard is the communication
mechanism.

The local framework is implemented and has been run against Amazon Nova Pro on two architecture-review scenarios (see
`strands-py/tests_integ/adhocracy/RESULTS.md`). Those runs show the protocol converges, but coordination used 54% to 61%
of member input tokens, and there is no comparison with Graph or agents-as-tools yet. A DynamoDB store and a host-driven A2A transport exist. The store passes the backend conformance tests against moto and
against a real DynamoDB table in us-east-1 (6 tests, including 20 concurrent appends and claims). The A2A transport has
run only over in-process ASGI and localhost sockets, not on AgentCore. The feature stays experimental until the
comparison with other patterns and real distributed validation satisfy the repository's graduation criteria.

## Problem

Strands supports agents as tools, workflows in application code, Graph, and Swarm. None represents peers that work in
parallel against a durable shared communication space.

### Current State

- An agent-as-tool hierarchy gives one model authority to select specialists.
- An application workflow fixes control in code.
- Graph fixes nodes and edges in advance. It can run branches in parallel, but the developer defines the path.
- Swarm lets agents choose handoffs, but only one Python member is active at a time. `A2AAgent` is not supported in a
  Swarm.
- `invocation_state` reaches local tools but is ignored by `A2AAgent`; the A2A server constructs a new invocation state
  from its request context. It cannot hold distributed shared state.

A team that needs independent analysis, visible disagreement, concurrent claims, and restart-safe observation must
build its own store, message protocol, stop policy, role enforcement, and accounting. Implementing those pieces in
application prompts makes identity, provenance, limits, and termination model-controlled when they need deterministic
enforcement.

## Proposal

### Recommended: Experimental `Adhocracy`

`Adhocracy` extends `MultiAgentBase`. It uses one `BlackboardStore` per deployment and one session partition per request.
Each local member runs an independent observe-decide-write loop. Model-authored actions pass through `bb_*` tools. The
framework assigns author, provenance, sequence, timestamp, and turn. It enforces role rights, entry size, atomic claims,
synchronous wait rules, budgets, and deterministic stop.

A reporter is separate from the squad. `AdhocracyReporter` attaches `bb_open`, `bb_status`, and `bb_report` to an
ordinary `Agent`, so that agent can be served by `A2AServer`. The reporter never gets participant tools and cannot write
analysis or results.

**Pros:**

- Represents peer coordination without pretending a scheduler is an orchestrator.
- Keeps local and distributed designs on the same store and entry contract.
- Composes as a Graph node through `MultiAgentBase`.
- Makes identity, provenance, stop, limits, and role rights deterministic.
- Preserves disagreements in the final report instead of assigning an arbiter.

**Cons:**

- Shared communication increases model calls and prompt cost.
- Append-only history needs summaries and bounded context.
- Distributed operation requires an external store and authenticated transport.
- An atomic sequence and claim contract is stronger than the SDK's generic blob `Storage` interface.
- The public term `Adhocracy` needs explanation for users unfamiliar with the organizational model.

### Alternative: Call the Pattern `Blackboard`

Name the host after its shared data structure.

- **Pros:** The term is established in AI systems and immediately indicates shared state.
- **Cons:** It conflates the coordination model with its storage mechanism and gives no name to the peer organization.
  The chosen API keeps `BlackboardStore` and `BlackboardEntry`, where that name is precise.

### Alternative: Build a Graph

Represent each specialist as a Graph node and add fan-out/fan-in edges.

- **Pros:** Existing stable API, parallel branches, hooks, limits, and nesting.
- **Cons:** The developer still defines the route. Peers cannot independently claim emerging topics or converse through
  a durable common channel without an application-specific protocol.

### Alternative: Extend Swarm

Add parallel turns and remote members to Swarm.

- **Pros:** Reuses an autonomous-team concept.
- **Cons:** It changes Swarm's sequential handoff semantics and its termination model. A blackboard is not a handoff;
  several members remain active and communicate without transferring control.

### Alternative: Separate Package

Publish an integration outside the SDK.

- **Pros:** Faster iteration and no new SDK surface.
- **Cons:** It cannot provide first-class `MultiAgentBase`, hooks, streaming events, Graph nesting, or common result
  semantics without duplicating internals.

## Developer Experience

```python
from strands import Agent
from strands.experimental.adhocracy import (
    Adhocracy,
    AdhocracyConfig,
    AdhocracyReporter,
    SquadMember,
)

budget = Agent(name="budget", system_prompt="Analyze budget constraints.")
risk = Agent(name="risk", system_prompt="Challenge unsupported assumptions.")

team = Adhocracy(
    [
        SquadMember("budget", budget),
        SquadMember("risk", risk),
    ],
    config=AdhocracyConfig(
        max_entries=100,
        token_budget=40_000,
        execution_timeout=300,
    ),
)

result = team("Review this proposal")
print(result.stop_reason)
print(result.results["reporter"])

# Optional ordinary-Agent entry point for A2A or AgentCore.
reporter_agent = Agent(name="reporter", system_prompt="Open the session and return its report.")
AdhocracyReporter(reporter_agent, team)
```

A local squad member receives six tools:

- `bb_read`
- `bb_post` for `analysis` and `result`
- `bb_comment`
- `bb_claim`
- `bb_send`
- `bb_pass`

The model-facing schemas omit `author`, `session_id`, `seq`, `turn`, and `provenance`.

### Public API Proposed in Phase 1

```python
Adhocracy(
    squad: Sequence[SquadMember],
    *,
    roster: Sequence[SquadIdentity] | None = None,
    store: BlackboardStore | None = None,
    notifier: Notifier | None = None,
    transport_factory: MemberCycleTransportFactory | None = None,
    report_policy: ReportPolicy | None = None,
    activation_policy: ActivationPolicy | None = None,
    context_policy: ContextPolicy | None = None,
    stop_policy: StopPolicy | None = None,
    validation_policy: EntryValidationPolicy | None = None,
    config: AdhocracyConfig | None = None,
    hooks: list[HookProvider] | None = None,
    plugins: list[MultiAgentPlugin] | None = None,
    id: str = "default_adhocracy",
    trace_attributes: Mapping[str, AttributeValue] | None = None,
)

SquadMember(
    name: str,
    executor: AgentBase,
    mode: Literal["local", "proxy", "direct"] = "local",
    description: str | None = None,
    allowed_kinds: frozenset[EntryKind] = PARTICIPANT_ENTRY_KINDS,
)

SquadIdentity(name: str, description: str | None = None)

AdhocracyConfig(
    max_entries: int = 200,
    max_entry_tokens: int = 375,
    context_entries: int = 20,
    summary_interval: int = 25,
    token_budget: int | None = None,
    execution_timeout: float | None = 900.0,
    poll_interval: float = 0.01,
    max_cycles_per_participant: int = 50,
    max_active_claims_per_member: int = 1,
    max_writes_per_cycle: int | None = None,
    cursor_mode: Literal["agent", "store"] = "agent",
    session_ttl: int | None = None,
    reporter_name: str = "reporter",
)
```

`max_entry_tokens` uses the SDK's dependency-free four-characters-per-token fallback for deterministic validation. A
later model-aware context policy may use provider token counting before this API stabilizes.

Activation, context selection, stop, validation, and report generation are developer-replaceable policies. Their
defaults remain deterministic, and no squad member can select or modify them. Every policy is a `Protocol` with
`**kwargs` for additive evolution.

### Store Contract

`BlackboardStore` is purpose-specific rather than another generic blob backend:

```python
class BlackboardStore(Protocol):
    @property
    def capabilities(self) -> StoreCapabilities: ...

    async def create_session(self, session_id: str, ttl: int | None = None, **kwargs: object) -> None: ...
    async def append(self, session_id: str, entry: BlackboardEntry, **kwargs: object) -> int: ...
    async def read(
        self,
        session_id: str,
        after: BlackboardCursor | None,
        reader: str,
        kinds: set[EntryKind] | None = None,
        limit: int = 100,
        **kwargs: object,
    ) -> tuple[list[BlackboardEntry], BlackboardCursor]: ...
    async def snapshot(
        self, session_id: str, reader: str | None = None, **kwargs: object
    ) -> list[BlackboardEntry]: ...
    async def get_cursor(self, session_id: str, reader: str, **kwargs: object) -> BlackboardCursor: ...
    async def commit_cursor(
        self, session_id: str, reader: str, cursor: BlackboardCursor, **kwargs: object
    ) -> None: ...
    async def claim(self, session_id: str, topic: str, author: str, **kwargs: object) -> bool: ...
```

The administrative `snapshot(reader=None)` operation supports deterministic stop and reporter status. Standard reads
return only broadcasts or entries addressed to the reader. That filter is not a confidentiality boundary.

The in-memory backend provides total, gap-free ordering for successful appends; idempotence by `entry_id`; durable
cursors for the lifetime of the backend; atomic claims; and lazy TTL expiry. A reusable conformance suite verifies order
under concurrent appends, no loss, recipient filtering, cursor resume, simulated reader restart, and exclusive claims.

### Stop Policy

`should_stop` is pure with respect to board state and explicit framework counters. Safety reasons take precedence in
this order: error entry, `max_entries`, token budget, execution timeout, then quiescence. Quiescence requires every
configured member to have joined and passed after the most recent useful entry. A final report is written after terminal
stop even when the report makes the physical entry count one greater than `max_entries`.

### Messaging

- Async direct and broadcast messages append and return immediately.
- Sync messages require one recipient and an explicit positive timeout.
- A member holding a claim cannot send synchronously.
- A wait-for graph rejects mutual waits before they block.
- Timeout and deadlock failures append explicit error entries.
- `warning` messages interrupt the member. Resumption writes an `ack` correlated to the warning.
- `error` messages deterministically fail the session.

### Local and Remote Members

- `local`: a Strands `Agent` receives tools bound through a framework-owned `ContextVar`. Internal identity and session
  state do not use the caller-owned `invocation_state`.
- `proxy`: the host sends a bounded context to an `AgentBase`, including `A2AAgent`, and writes the returned content.
- `direct`: a separately hosted `AdhocracyWorker` reads and writes the shared store and executes the same
  `SquadMemberRunner` used by local mode. A `MemberCycleTransport` carries only typed cycle requests.

`MemberCycleTransportFactory` is injectable. The built-in local implementation registers in-process handlers. A2A,
HTTP, queues, or third-party transports can implement the same protocol without changing member code. Member identity
is bound to the receiving worker and never accepted from `MemberCycleRequest`.

The model follows an enforced mutual-adjustment protocol: a model-authored result requires a winning claim reference,
completed topics cannot be reclaimed, and comments are idempotent per author and referenced entry. Setting
`max_writes_per_cycle=1` forces re-observation between claim, result, review, and pass.

## Additional Details

<details>
<summary>LLM and framework boundary</summary>

| Cycle step | Owner | Phase 1 implementation |
|---|---|---|
| Activation | Framework | `ActivationPolicy`, `_run_participant_loop`, `Notifier` |
| Stop check | Framework | `StopPolicy`, `_refresh_stop_decision` |
| Unread retrieval | Framework | `BlackboardStore.read`, `_reader_cursor` |
| Context construction | Framework | `ContextPolicy`, `_build_context_prompt` |
| Understand entries | LLM | Local `Agent` invocation |
| Choose action | LLM | Choice among `bb_*` tools |
| Choose topic | LLM proposes | `bb_claim`; store decides exclusivity |
| Reason and produce | LLM or business tool | `bb_post`; trusted `post_tool_result` |
| Choose recipient and mode | LLM proposes | `_send_message` validates and routes |
| Write | Framework | `_append_participant_entry`, `_validate_entry` |
| Commit cursor | Framework | `_commit_reader_cursor`, only after processing |
| Budgets and traces | Framework | `_record_completed_cycle`, `should_stop`, hooks, typed events |

The framework also owns:

- identity through `SquadMember.name`;
- `provenance="tool"` only through the trusted `post_tool_result` API;
- reporter and member entry-kind allowlists;
- sequence, timestamps, turns, content bounds, claims, and recipient filtering;
- stop and resume state;
- synchronous timeout and deadlock detection.

Tests drive a simulated model that supplies forged `author` and `provenance` fields. The committed entry still carries
the framework member identity and `provenance="llm"`.

</details>

<details>
<summary>Hooks, streaming, results, and Graph composition</summary>

`Adhocracy` emits existing lifecycle hooks:

- `MultiAgentInitializedEvent`
- `BeforeMultiAgentInvocationEvent` / `AfterMultiAgentInvocationEvent`
- `BeforeNodeCallEvent` / `AfterNodeCallEvent`

It emits existing stream event shapes:

- `multiagent_node_start`
- `multiagent_node_stream`
- `multiagent_node_stop`
- `multiagent_result`

It adds `blackboard_entry`. `AdhocracyResult` extends `MultiAgentResult`, with a `NodeResult` for every member and the
reporter, cumulative model usage, execution count and time, session id, stop reason, order, and final entries.

A Graph accepts `Adhocracy` as a node because it extends `MultiAgentBase`; this is covered by an automated test.

</details>

<details>
<summary>Security</summary>

- Board content is delimited JSON and explicitly labeled untrusted data in each member prompt.
- Context resets between cycles and contains a bounded tail, references to the member's entries, and the latest summary.
- Direct-message filtering is routing, not confidentiality. Distributed deployments need IAM or an application gateway.
- Reporter and member write rights are code-enforced.
- Model tools cannot set author, provenance, sequence, timestamp, turn, or session id.
- A risk member should challenge unsupported claims. Tool provenance does not make tool output correct; it only records
  that a real tool produced it.
- No secrets or real personal data belong on the board. A DynamoDB backend must use TTL, encryption, and no public
  access.

</details>

<details>
<summary>Compatibility and phase status</summary>

The feature is additive under `strands.experimental.adhocracy`. It changes no stable `Agent`, `Graph`, `Swarm`,
`A2AServer`, or `A2AAgent` signature or behavior. Existing hook and event types are reused.

**Implemented and tested locally in Phase 1:**

- in-memory store and reusable conformance suite;
- local simulated-model members;
- one locally mocked `A2AAgent` in proxy mode;
- reporter entry point and tools;
- role and metadata enforcement;
- bounded untrusted context;
- quiescence, entry, token, duration, and cycle limits;
- direct/broadcast filtering, sync response, timeout, deadlock detection, claim restriction, warning interrupt/resume;
- hooks, stream events, cumulative token accounting, per-cycle coordination estimates, and Graph nesting;
- shared `SquadMemberRunner` parity through local and simulated direct transports;
- claim-backed results, completed-topic protection, idempotent comments, and optional one-write cycles.

**Implemented and tested locally in Phase 2:**

- agreement and conflict architecture-review scenarios on `us.amazon.nova-pro-v1:0`;
- ordinary model-backed reporter entry point;
- measured calls, tokens, duration, list-price estimate, and coordination/work attribution;
- Ergo smoke test and documented capped exploratory failures.

Measured results are in `strands-py/tests_integ/adhocracy/RESULTS.md`.

**Not implemented or tested yet:**

- DynamoDB under sustained contention and with TTL deletion (conformance passes on a real table);
- an immediate infrastructure notifier;
- the host-driven A2A transport across real networks (implemented, tested in-process over ASGI only);
- AgentCore deployment;
- Terraform, IAM validation, and teardown;
- quantitative comparison with agents-as-tools and Graph.

</details>

## Open Questions

1. Should `Adhocracy` remain the stable name after experimental feedback, or should stable promotion use a more familiar
   pattern name while retaining this coordination vocabulary in documentation?
2. Should a DynamoDB implementation live in this package, in the AWS-maintained storage repository, or behind a small
   adapter package? `boto3` is already a core Python dependency, so a new dependency extra would not isolate it.
3. Can a direct distributed member bind `session_id` to authenticated A2A request metadata without a custom client? The
   current `A2AAgent` sends text and ignores keyword arguments.
4. Can DynamoDB IAM enforce author-level writes with a session partition key, or must an application authorization layer
   enforce author and kind?
5. Which immediate notifier should a first infrastructure adapter test: SQS, SNS, or EventBridge?

AWS test resources will be provisioned only through Terraform and tagged as one test deployment. The Terraform state,
resource inventory, and destroy command will be retained. Apply still requires explicit confirmation; teardown is not
automatic because idle AgentCore runtimes do not incur invocation charges, while associated storage and logs remain
separately visible.

## Future direction: the board as an AgentCore Runtime

Not implemented. A third `BlackboardStore` and `Notifier` implementation could run the board as its own AgentCore
Runtime service, with these properties:

- Every worker uses the same runtime session id as the Adhocracy session id. This unifies the conversation and routes
  every participant to the same board instance, so session isolation comes from the runtime.
- The board is not durable. Ending the runtime session ends the board, so no eviction logic is needed.
- A single writer process makes append and claim atomic without transactions, and its stream can push new entries,
  which serves as the immediate notifier.
- The service can check the caller's identity before accepting a write, which answers open question 4.
- Anything that must outlive a session, such as final reports and decisions, is stored in AgentCore Memory.

Open points: the idle and maximum lifetime of a runtime session must exceed the longest Adhocracy session, and the
routing of all participants to one runtime session must be verified against the AgentCore documentation.

## Sources

- https://github.com/strands-agents/harness-sdk
- https://strandsagents.com/docs/user-guide/sdk/multi-agent/multi-agent-patterns/
- https://strandsagents.com/docs/user-guide/sdk/multi-agent/graph/
- https://strandsagents.com/docs/user-guide/sdk/multi-agent/swarm/
- https://strandsagents.com/docs/user-guide/sdk/multi-agent/agent-to-agent/
- https://strandsagents.com/docs/user-guide/sdk/multi-agent/a2a-server-configuration/
- https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-a2a.html
- https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-a2a-protocol-contract.html
- Henry Mintzberg, *Structure in Fives: Designing Effective Organizations*.
