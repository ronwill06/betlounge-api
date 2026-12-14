"""Parse and fingerprint predeclared player-prop decisions for offline audits."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone

from .historical_ingestion import _number, sha256_rows
from .player_prop_dataset import PlayerDecision, _validate_decisions


DECISION_DIGEST_FORMAT = "betlounge-player-decisions-v1"
TIMESTAMP_FIELDS = ("target_start", "as_of", "schedule_available_at")


class DecisionDigestMismatchError(ValueError):
    """The supplied decision file and lines differ from the registered inputs."""


def instant(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("include a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("include an explicit UTC offset")
    return parsed.astimezone(timezone.utc)


def parse_decision(data: dict) -> PlayerDecision:
    fields = dict(data)
    for key in TIMESTAMP_FIELDS:
        fields[key] = instant(fields.get(key))
    return PlayerDecision(**fields)


def _require_rows(rows: object) -> list[dict]:
    if (not isinstance(rows, list) or not rows
            or any(not isinstance(row, dict) for row in rows)):
        raise ValueError("a nonempty decisions array is required")
    return rows


def parse_decisions(rows: object) -> tuple[PlayerDecision, ...]:
    return tuple(parse_decision(row) for row in _require_rows(rows))


def parse_decisions_with_lines(
    rows: object, *, require_lines: bool,
) -> tuple[tuple[PlayerDecision, ...], dict[PlayerDecision, float]]:
    decisions: list[PlayerDecision] = []
    lines: dict[PlayerDecision, float] = {}
    for row in _require_rows(rows):
        fields = dict(row)
        line = fields.pop("line", None)
        decision = parse_decision(fields)
        if require_lines or "line" in row:
            lines[decision] = _number(line, "line")
        decisions.append(decision)
    return tuple(decisions), lines


def canonical_decision_rows(
    decisions: tuple[PlayerDecision, ...], lines: float | dict[PlayerDecision, float],
    *, include_fixtures: bool,
) -> list[dict]:
    _validate_decisions(decisions, include_fixtures=include_fixtures)
    rows = []
    for decision in sorted(decisions, key=lambda item: item.key):
        row = asdict(decision)
        for field in TIMESTAMP_FIELDS:
            row[field] = row[field].astimezone(timezone.utc).isoformat()
        line = lines[decision] if isinstance(lines, dict) else lines
        # Treat equivalent positive and negative zero lines identically.
        row["line"] = _number(line, "line") or 0.0
        rows.append(row)
    return rows


def _decision_digest(rows: list[dict]) -> str:
    return sha256_rows([{"format": DECISION_DIGEST_FORMAT}, *rows])


def verify_decision_digest(
    decisions: tuple[PlayerDecision, ...], lines: float | dict[PlayerDecision, float],
    *, expected: str | None, include_fixtures: bool, fingerprint: bool = False,
) -> str | None:
    """Return the recorded or requested digest after checking any expected value."""
    if expected is None and not fingerprint:
        return None
    rows = canonical_decision_rows(decisions, lines, include_fixtures=include_fixtures)
    digest = _decision_digest(rows)
    if expected is not None and digest != expected:
        raise DecisionDigestMismatchError("The decision file and lines do not match the expected digest.")
    return digest


def decision_file_report(rows: list[dict]) -> dict:
    return {
        "format": DECISION_DIGEST_FORMAT,
        "decisions": len(rows),
        "games": len({row["game_id"] for row in rows}),
        "decisions_sha256": _decision_digest(rows),
    }
