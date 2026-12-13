"""Deterministic context, reporting, and stop policies for blackboard sessions."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from ._types import (
    PARTICIPANT_ENTRY_KINDS,
    REPORTER_ENTRY_KINDS,
    USEFUL_ENTRY_KINDS,
    AdhocracyConfig,
    AdhocracyStatus,
    BlackboardEntry,
    BlackboardValidationError,
    EntryKind,
    StopDecision,
)


def should_stop(
    entries: Sequence[BlackboardEntry],
    participants: Sequence[str],
    config: AdhocracyConfig,
    *,
    elapsed_seconds: float,
    total_tokens: int,
) -> StopDecision:
    """Evaluate deterministic stop conditions from board state and framework counters.

    Safety failures take precedence over quiescence so the report records a breached limit even
    when every participant happened to pass at the same boundary.

    Args:
        entries: Complete ordered session snapshot.
        participants: Expected squad member names.
        config: Session limits.
        elapsed_seconds: Active wall-clock time measured by the host.
        total_tokens: Accumulated participant token usage.

    Returns:
        Stop decision and stable reason.
    """
    error_entry = next(
        (entry for entry in reversed(entries) if entry.kind == "message" and entry.severity == "error"), None
    )
    if error_entry is not None:
        return StopDecision(True, "error", f"error entry {error_entry.entry_id} from {error_entry.author}")
    if len(entries) >= config.max_entries:
        return StopDecision(True, "max_entries", f"entry limit reached: {config.max_entries}")
    if config.token_budget is not None and total_tokens >= config.token_budget:
        return StopDecision(True, "token_budget", f"token budget reached: {config.token_budget}")
    if config.execution_timeout is not None and elapsed_seconds >= config.execution_timeout:
        return StopDecision(True, "execution_timeout", f"execution timeout reached: {config.execution_timeout}s")

    expected = set(participants)
    joined = {entry.author for entry in entries if entry.kind == "join"}
    if not expected or not expected.issubset(joined):
        return StopDecision(False)

    useful_sequences = [entry.seq for entry in entries if entry.kind in USEFUL_ENTRY_KINDS and entry.seq is not None]
    last_useful_sequence = max(useful_sequences, default=0)
    latest_pass: dict[str, int] = {}
    for entry in entries:
        if entry.kind == "pass" and entry.author in expected and entry.seq is not None:
            latest_pass[entry.author] = entry.seq
    if all(latest_pass.get(participant, 0) > last_useful_sequence for participant in expected):
        return StopDecision(True, "quiescence", "every joined participant passed after the last useful entry")
    return StopDecision(False)


@runtime_checkable
class StopPolicy(Protocol):
    """Replaceable deterministic session-stop policy."""

    def __call__(
        self,
        entries: Sequence[BlackboardEntry],
        participants: Sequence[str],
        config: AdhocracyConfig,
        *,
        elapsed_seconds: float,
        total_tokens: int,
        **kwargs: Any,
    ) -> StopDecision:
        """Evaluate whether the session must stop."""
        ...


class DefaultStopPolicy:
    """Apply the built-in safety and quiescence rules."""

    def __call__(
        self,
        entries: Sequence[BlackboardEntry],
        participants: Sequence[str],
        config: AdhocracyConfig,
        *,
        elapsed_seconds: float,
        total_tokens: int,
        **kwargs: Any,
    ) -> StopDecision:
        """Delegate to :func:`should_stop`."""
        return should_stop(
            entries,
            participants,
            config,
            elapsed_seconds=elapsed_seconds,
            total_tokens=total_tokens,
        )


@runtime_checkable
class ActivationPolicy(Protocol):
    """Choose when framework scheduling should activate one squad member."""

    def should_activate(
        self,
        entries: Sequence[BlackboardEntry],
        member: str,
        **kwargs: Any,
    ) -> bool:
        """Return whether a member needs another observe-decide-write cycle."""
        ...


class OnBoardChangeActivationPolicy:
    """Activate until the member passes after the latest useful entry."""

    def should_activate(
        self,
        entries: Sequence[BlackboardEntry],
        member: str,
        **kwargs: Any,
    ) -> bool:
        """Return false while an up-to-date pass remains valid."""
        last_useful = max(
            (entry.seq or 0 for entry in entries if entry.kind in USEFUL_ENTRY_KINDS),
            default=0,
        )
        return not any(
            entry.kind == "pass" and entry.author == member and entry.seq is not None and entry.seq > last_useful
            for entry in entries
        )


@runtime_checkable
class ContextPolicy(Protocol):
    """Select the bounded blackboard data shown to one member."""

    def select(
        self,
        entries: Sequence[BlackboardEntry],
        reader: str,
        limit: int,
        **kwargs: Any,
    ) -> list[BlackboardEntry]:
        """Return entries in ascending sequence order."""
        ...


class RecentReferencesContextPolicy:
    """Select a recent tail, references to the reader, and the latest summary."""

    def select(
        self,
        entries: Sequence[BlackboardEntry],
        reader: str,
        limit: int,
        **kwargs: Any,
    ) -> list[BlackboardEntry]:
        """Build the default bounded context."""
        recent = list(entries[-limit:])
        own_ids = {entry.entry_id for entry in entries if entry.author == reader}
        references = [entry for entry in entries if entry.ref in own_ids]
        summaries = [entry for entry in entries if entry.kind == "summary"]
        selected = {entry.entry_id: entry for entry in [*recent, *references, *summaries[-1:]]}
        return sorted(selected.values(), key=lambda entry: entry.seq or 0)


@runtime_checkable
class EntryValidationPolicy(Protocol):
    """Validate role rights and entry shape before persistence."""

    def validate(
        self,
        entry: BlackboardEntry,
        *,
        role: Literal["participant", "reporter"],
        allowed_kinds: frozenset[EntryKind] | None,
        config: AdhocracyConfig,
        participants: Sequence[str],
        reporter_name: str,
        **kwargs: Any,
    ) -> None:
        """Raise a validation error when an entry is not allowed."""
        ...


class DefaultEntryValidationPolicy:
    """Enforce protocol role rights, recipients, modes, and token bounds."""

    def validate(
        self,
        entry: BlackboardEntry,
        *,
        role: Literal["participant", "reporter"],
        allowed_kinds: frozenset[EntryKind] | None,
        config: AdhocracyConfig,
        participants: Sequence[str],
        reporter_name: str,
        **kwargs: Any,
    ) -> None:
        """Validate one framework-authored entry."""
        if not entry.content.strip():
            raise BlackboardValidationError("entry content must not be empty")
        estimated_tokens = (len(entry.content) + 3) // 4
        if estimated_tokens > config.max_entry_tokens:
            raise BlackboardValidationError(
                f"entry content exceeds the estimated {config.max_entry_tokens}-token limit"
            )
        role_kinds = REPORTER_ENTRY_KINDS if role == "reporter" else PARTICIPANT_ENTRY_KINDS
        permitted = role_kinds if allowed_kinds is None else role_kinds & allowed_kinds
        if entry.kind not in permitted:
            raise BlackboardValidationError(f"role '{role}' cannot write entry kind '{entry.kind}'")
        if entry.to is not None and entry.to not in participants and entry.to != reporter_name:
            raise BlackboardValidationError(f"unknown entry recipient '{entry.to}'")
        if entry.kind != "message" and (entry.mode != "async" or entry.severity != "info"):
            raise BlackboardValidationError("mode and severity are only configurable for message entries")
        if entry.kind == "comment" and entry.ref is None:
            raise BlackboardValidationError("comment entries require ref")


def build_status(
    session_id: str,
    entries: Sequence[BlackboardEntry],
    participants: Sequence[str],
    config: AdhocracyConfig,
    *,
    elapsed_seconds: float,
    total_tokens: int,
    stop_policy: StopPolicy | None = None,
) -> AdhocracyStatus:
    """Build the reporter's read-only status view."""
    decision = (stop_policy or DefaultStopPolicy())(
        entries,
        participants,
        config,
        elapsed_seconds=elapsed_seconds,
        total_tokens=total_tokens,
    )
    joined = {entry.author for entry in entries if entry.kind == "join"}
    latest_useful = max(
        (entry.seq or 0 for entry in entries if entry.kind in USEFUL_ENTRY_KINDS),
        default=0,
    )
    passed = {
        entry.author
        for entry in entries
        if entry.kind == "pass" and entry.seq is not None and entry.seq > latest_useful
    }
    active = joined - passed
    return AdhocracyStatus(
        session_id=session_id,
        entry_count=len(entries),
        joined_participants=tuple(name for name in participants if name in joined),
        active_participants=tuple(name for name in participants if name in active),
        total_tokens=total_tokens,
        stop=decision,
    )


@runtime_checkable
class ReportPolicy(Protocol):
    """Content policy for summaries and the final report.

    The host, not this policy, decides when writing is allowed and supplies immutable stop facts.
    """

    async def summarize(
        self,
        entries: Sequence[BlackboardEntry],
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        """Return a bounded board summary."""
        ...

    async def report(
        self,
        entries: Sequence[BlackboardEntry],
        participants: Sequence[str],
        decision: StopDecision,
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        """Return a bounded final report without resolving disagreements."""
        ...


class DeterministicReportPolicy:
    """Non-LLM reporter used for local tests and deterministic execution."""

    async def summarize(
        self,
        entries: Sequence[BlackboardEntry],
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        """Summarize counts and each participant's latest substantive entry."""
        counts = Counter(entry.kind for entry in entries)
        latest_by_author: dict[str, BlackboardEntry] = {}
        for entry in entries:
            if entry.kind in {"analysis", "result", "comment", "message"}:
                latest_by_author[entry.author] = entry
        payload = {
            "entry_counts": dict(sorted(counts.items())),
            "latest": {
                author: {"kind": entry.kind, "content": entry.content}
                for author, entry in sorted(latest_by_author.items())
            },
        }
        return _truncate(json.dumps(payload, ensure_ascii=False, sort_keys=True), max_tokens)

    async def report(
        self,
        entries: Sequence[BlackboardEntry],
        participants: Sequence[str],
        decision: StopDecision,
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        """Report tool results, positions, and unresolved comments without adjudicating them."""
        sections = [
            f"Stop reason: {decision.reason or 'unknown'}.",
            f"Stop detail: {decision.detail or 'none'}.",
            "Participant positions:",
        ]
        position_tokens = max(25, (max_tokens - 80) // max(1, len(participants)))
        for participant in participants:
            results = [entry for entry in entries if entry.author == participant and entry.kind == "result"]
            analyses = [entry for entry in entries if entry.author == participant and entry.kind == "analysis"]
            positions = results or analyses
            if not positions:
                sections.append(f"- {participant}: no substantive entry")
                continue
            latest = positions[-1]
            provenance = f", provenance={latest.provenance}" if latest.kind == "result" else ""
            content = _truncate(latest.content, position_tokens)
            sections.append(f"- {participant} [{latest.kind}{provenance}]: {content}")

        comments = [entry for entry in entries if entry.kind == "comment"]
        sections.append("Unresolved comments:")
        if comments:
            sections.extend(f"- {entry.author} on {entry.ref or 'unspecified'}: {entry.content}" for entry in comments)
        else:
            sections.append("- none recorded")
        return _truncate("\n".join(sections), max_tokens)


def _truncate(content: str, max_tokens: int) -> str:
    """Truncate framework-generated prose to an estimated token bound."""
    max_characters = max_tokens * 4
    if len(content) <= max_characters:
        return content
    if max_characters <= 3:
        return content[:max_characters]
    return f"{content[: max_characters - 3]}..."
