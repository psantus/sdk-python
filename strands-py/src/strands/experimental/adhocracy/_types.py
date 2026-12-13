"""Types for the experimental blackboard multi-agent pattern."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from ...agent.base import AgentBase
from ...multiagent.base import MultiAgentResult

EntryKind = Literal[
    "request",
    "join",
    "analysis",
    "intent",
    "result",
    "comment",
    "message",
    "ack",
    "pass",
    "summary",
    "report",
]
EntryMode = Literal["async", "sync"]
EntrySeverity = Literal["info", "warning", "error"]
EntryProvenance = Literal["llm", "tool"]
PostKind = Literal["analysis", "result"]
ParticipantMode = Literal["local", "proxy", "direct"]
CursorMode = Literal["agent", "store"]
AdhocracyCycleType = Literal["coordination", "substantive", "mixed", "none"]
AdhocracyStopReason = Literal[
    "quiescence",
    "max_entries",
    "token_budget",
    "execution_timeout",
    "error",
    "cancelled",
    "interrupted",
]

PARTICIPANT_ENTRY_KINDS: frozenset[EntryKind] = frozenset(
    {"join", "analysis", "intent", "result", "comment", "message", "ack", "pass"}
)
REPORTER_ENTRY_KINDS: frozenset[EntryKind] = frozenset({"request", "summary", "report"})
USEFUL_ENTRY_KINDS: frozenset[EntryKind] = frozenset(
    {"request", "analysis", "intent", "result", "comment", "message", "summary"}
)


class BlackboardError(Exception):
    """Base error for blackboard execution."""


class BlackboardValidationError(BlackboardError, ValueError):
    """Raised when an entry or configuration violates the blackboard protocol."""


class BlackboardCapabilityError(BlackboardError):
    """Raised when a store does not provide a required capability."""


class BlackboardSessionStoppedError(BlackboardError):
    """Raised when a participant tries to write after deterministic stop."""


class BlackboardSessionExpiredError(BlackboardError):
    """Raised when an expired blackboard session is accessed."""


class BlackboardDeadlockError(BlackboardError):
    """Raised when a synchronous message would create a wait cycle."""


class BlackboardClaimHeldError(BlackboardError):
    """Raised when an agent sends synchronously while holding a claim."""


@dataclass(frozen=True)
class BlackboardEntry:
    """One append-only blackboard entry.

    Framework code supplies identity, sequence, timestamp, turn, and provenance. Model-facing
    tools never accept those fields.
    """

    session_id: str
    author: str
    kind: EntryKind
    content: str
    provenance: EntryProvenance
    turn: int
    seq: int | None = None
    entry_id: str = field(default_factory=lambda: str(uuid4()))
    to: str | None = None
    mode: EntryMode = "async"
    severity: EntrySeverity = "info"
    ref: str | None = None
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BlackboardEntry:
        """Restore an entry from its serialized representation.

        Args:
            data: Serialized entry fields.
        """
        return cls(**data)

    def is_visible_to(self, reader: str | None) -> bool:
        """Return whether a reader may receive this entry through the standard filter.

        ``reader=None`` is the administrative view used by deterministic framework policies and
        the reporter. It is not a confidentiality boundary.
        """
        return reader is None or self.to is None or self.to == reader


@dataclass(frozen=True)
class StoreCapabilities:
    """Optional capabilities implemented by a blackboard store."""

    supports_atomic_claim: bool = False
    supports_ttl: bool = False
    supports_push: bool = False


@dataclass(frozen=True)
class SquadIdentity:
    """Transport-neutral public identity advertised to other squad members."""

    name: str
    description: str | None = None

    def __post_init__(self) -> None:
        """Reject identities that cannot be addressed."""
        if not self.name.strip():
            raise BlackboardValidationError("squad identity name must not be empty")


@dataclass(frozen=True)
class SquadMember:
    """A member of the adhocratic squad.

    Attributes:
        name: Framework-owned participant identity.
        executor: Local Strands agent or remote ``A2AAgent`` compatible with ``AgentBase``.
        mode: ``local`` runs with blackboard tools, ``proxy`` lets the host relay a bounded
            context to a remote agent, and ``direct`` is reserved for a separately hosted
            participant that accesses the shared store itself.
        description: Developer-controlled capability description shown in the squad roster.
        allowed_kinds: Entry kinds this participant may write. The framework intersects this
            with the protocol's participant allowlist.
    """

    name: str
    executor: AgentBase
    mode: ParticipantMode = "local"
    description: str | None = None
    allowed_kinds: frozenset[EntryKind] = PARTICIPANT_ENTRY_KINDS

    def __post_init__(self) -> None:
        """Validate participant configuration."""
        if not self.name.strip():
            raise BlackboardValidationError("participant name must not be empty")
        if self.mode not in {"local", "proxy", "direct"}:
            raise BlackboardValidationError(f"unsupported participant mode '{self.mode}'")
        invalid_kinds = self.allowed_kinds - PARTICIPANT_ENTRY_KINDS
        if invalid_kinds:
            raise BlackboardValidationError(
                f"participant '{self.name}' has forbidden entry kinds: {sorted(invalid_kinds)}"
            )

    def identity(self) -> SquadIdentity:
        """Return the cloud-neutral roster identity for this member."""
        description = self.description or getattr(self.executor, "description", None)
        return SquadIdentity(name=self.name, description=description)


@dataclass(frozen=True)
class AdhocracyConfig:
    """Deterministic limits and policy inputs for one Adhocracy host."""

    max_entries: int = 200
    max_entry_tokens: int = 375
    context_entries: int = 20
    summary_interval: int = 25
    token_budget: int | None = None
    execution_timeout: float | None = 900.0
    poll_interval: float = 0.01
    max_cycles_per_participant: int = 50
    max_active_claims_per_member: int = 1
    max_writes_per_cycle: int | None = None
    cursor_mode: CursorMode = "agent"
    session_ttl: int | None = None
    reporter_name: str = "reporter"

    def __post_init__(self) -> None:
        """Validate every deterministic limit."""
        positive_integers = {
            "max_entries": self.max_entries,
            "max_entry_tokens": self.max_entry_tokens,
            "context_entries": self.context_entries,
            "summary_interval": self.summary_interval,
            "max_cycles_per_participant": self.max_cycles_per_participant,
            "max_active_claims_per_member": self.max_active_claims_per_member,
        }
        for name, value in positive_integers.items():
            if value < 1:
                raise BlackboardValidationError(f"{name} must be at least 1")
        if self.token_budget is not None and self.token_budget < 1:
            raise BlackboardValidationError("token_budget must be at least 1 when set")
        if self.max_writes_per_cycle is not None and self.max_writes_per_cycle < 1:
            raise BlackboardValidationError("max_writes_per_cycle must be at least 1 when set")
        if self.execution_timeout is not None and self.execution_timeout <= 0:
            raise BlackboardValidationError("execution_timeout must be greater than 0 when set")
        if self.poll_interval < 0:
            raise BlackboardValidationError("poll_interval must not be negative")
        if self.cursor_mode not in {"agent", "store"}:
            raise BlackboardValidationError(f"unsupported cursor_mode '{self.cursor_mode}'")
        if self.session_ttl is not None and self.session_ttl < 1:
            raise BlackboardValidationError("session_ttl must be at least 1 when set")
        if not self.reporter_name.strip():
            raise BlackboardValidationError("reporter_name must not be empty")


@dataclass(frozen=True)
class AdhocracyCycleMetric:
    """Observed model usage and estimated orchestration overhead for one member cycle."""

    member: str
    turn: int
    input_tokens: int
    cache_read_input_tokens: int
    cache_write_input_tokens: int
    effective_input_tokens: int
    output_tokens: int
    total_tokens: int
    model_calls: int
    protocol_input_tokens_estimate: int
    roster_input_tokens_estimate: int
    board_input_tokens_estimate: int
    tool_schema_tokens_estimate: int
    orchestration_input_tokens_estimate: int
    work_input_tokens_estimate: int
    action_kinds: tuple[EntryKind, ...]
    cycle_type: AdhocracyCycleType


@dataclass(frozen=True)
class StopDecision:
    """Deterministic result of evaluating the board stop policy."""

    should_stop: bool
    reason: AdhocracyStopReason | None = None
    detail: str = ""


@dataclass(frozen=True)
class AdhocracyStatus:
    """Read-only status returned to a reporter."""

    session_id: str
    entry_count: int
    joined_participants: tuple[str, ...]
    active_participants: tuple[str, ...]
    total_tokens: int
    stop: StopDecision


@dataclass
class AdhocracyResult(MultiAgentResult):
    """Result of one Adhocracy session."""

    session_id: str = ""
    stop_reason: AdhocracyStopReason | None = None
    execution_order: list[str] = field(default_factory=list)
    entries: list[BlackboardEntry] = field(default_factory=list)
    cycle_metrics: list[AdhocracyCycleMetric] = field(default_factory=list)
