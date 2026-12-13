"""Tests for deterministic Adhocracy policies."""

from dataclasses import replace

import pytest

from strands.experimental.adhocracy import (
    AdhocracyConfig,
    BlackboardEntry,
    DeterministicReportPolicy,
    EntryKind,
    EntrySeverity,
    StopDecision,
    should_stop,
)


def _entry(
    sequence: int,
    author: str,
    kind: EntryKind,
    *,
    severity: EntrySeverity = "info",
) -> BlackboardEntry:
    return BlackboardEntry(
        session_id="session",
        entry_id=f"entry-{sequence}",
        seq=sequence,
        author=author,
        kind=kind,
        content=f"content-{sequence}",
        provenance="llm",
        turn=1,
        severity=severity,
    )


def test_should_stop_requires_every_member_to_pass_after_last_useful_entry() -> None:
    config = AdhocracyConfig(max_entries=20)
    entries = [
        _entry(1, "reporter", "request"),
        _entry(2, "alice", "join"),
        _entry(3, "bob", "join"),
        _entry(4, "alice", "pass"),
        _entry(5, "bob", "analysis"),
        _entry(6, "bob", "pass"),
    ]

    tru_before = should_stop(entries, ["alice", "bob"], config, elapsed_seconds=1, total_tokens=0)
    tru_after = should_stop(
        [*entries, _entry(7, "alice", "pass")],
        ["alice", "bob"],
        config,
        elapsed_seconds=1,
        total_tokens=0,
    )

    assert tru_before.should_stop is False
    assert tru_after.should_stop is True
    assert tru_after.reason == "quiescence"


def test_should_stop_uses_deterministic_safety_precedence() -> None:
    entries = [
        _entry(1, "reporter", "request"),
        _entry(2, "alice", "join"),
        _entry(3, "alice", "pass"),
    ]
    config = AdhocracyConfig(max_entries=3, token_budget=1, execution_timeout=1)

    tru_decision = should_stop(entries, ["alice"], config, elapsed_seconds=2, total_tokens=2)

    assert tru_decision.reason == "max_entries"


def test_should_stop_detects_token_and_duration_budgets() -> None:
    entries = [_entry(1, "reporter", "request"), _entry(2, "alice", "join")]
    config = AdhocracyConfig(max_entries=20, token_budget=10, execution_timeout=5)

    tru_tokens = should_stop(entries, ["alice"], config, elapsed_seconds=1, total_tokens=10)
    tru_duration = should_stop(entries, ["alice"], config, elapsed_seconds=5, total_tokens=0)

    assert tru_tokens.reason == "token_budget"
    assert tru_duration.reason == "execution_timeout"


def test_should_stop_detects_error_message_before_other_limits() -> None:
    config = AdhocracyConfig(max_entries=20)
    error = replace(_entry(2, "alice", "message"), severity="error")

    tru_decision = should_stop(
        [_entry(1, "reporter", "request"), error],
        ["alice"],
        config,
        elapsed_seconds=0,
        total_tokens=0,
    )

    assert tru_decision.reason == "error"
    assert error.entry_id in tru_decision.detail


@pytest.mark.asyncio
async def test_report_preserves_every_member_position_under_content_bound() -> None:
    participants = ["security", "performance", "reliability", "cost"]
    entries = [
        replace(
            _entry(index + 1, participant, "result"),
            content=f"{participant}: " + "evidence " * 200,
        )
        for index, participant in enumerate(participants)
    ]

    tru_report = await DeterministicReportPolicy().report(
        entries,
        participants,
        StopDecision(True, "quiescence", "done"),
        max_tokens=160,
    )

    assert all(f"- {participant} [result" in tru_report for participant in participants)
    assert len(tru_report) <= 160 * 4
