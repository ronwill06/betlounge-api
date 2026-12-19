"""Historical player-stat normalization with point-in-time provenance.

This module deliberately does not fetch provider data. Callers must supply an
immutable snapshot manifest with an explicit availability timestamp. The
adapters never infer availability from a game date or result.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from hashlib import sha256
from math import isfinite
import json
import re
from typing import Any, Iterable, Iterator, Mapping, Sequence
from urllib.parse import quote

from app.prop_forecasting import Observation


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _nonempty(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _identifier(value: object, field: str) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field} must be a stable provider identifier")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{field} must be a stable provider identifier")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field} must be a stable provider identifier")
    return text


def _aware(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _timestamp(value: object, field: str) -> datetime:
    text = _nonempty(value, field)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    _aware(parsed, field)
    return parsed


def _number(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def _flag(row: Mapping[str, Any], field: str) -> bool:
    value = row.get(field)
    if value in (True, 1, 1.0):
        return True
    if value in (False, 0, 0.0, None):
        return False
    raise ValueError(f"{field} must be a boolean or 0/1")


def _source_id(*parts: object) -> str:
    encoded = []
    for index, part in enumerate(parts):
        text = _identifier(part, f"source ID part {index}")
        encoded.append(quote(text, safe="._-"))
    return ":".join(encoded)


def _canonical_row(row: Mapping[str, Any]) -> str:
    try:
        return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("provider rows must be JSON-compatible") from exc


def _dedupe_rows(
    rows: Iterable[Mapping[str, Any]], key_fields: Sequence[str]
) -> list[Mapping[str, Any]]:
    """Keep exact retries and reject two values for one provider record ID."""

    deduped: dict[tuple[str, ...], tuple[str, Mapping[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("provider rows must be mappings")
        key = tuple(_identifier(row.get(field), field) for field in key_fields)
        canonical = _canonical_row(row)
        existing = deduped.get(key)
        if existing is not None and existing[0] != canonical:
            raise ValueError(f"conflicting duplicate provider record: {key}")
        deduped[key] = (canonical, row)
    return [item[1] for _, item in sorted(deduped.items())]


class AvailabilityBasis(str, Enum):
    """Evidence supporting a snapshot's point-in-time availability."""

    PROVIDER_PUBLISHED_AT = "provider_published_at"
    FIRST_OBSERVED_AT = "first_observed_at"
    FIXTURE_DECLARED = "fixture_declared"


@dataclass(frozen=True)
class SourceSnapshot:
    """Immutable manifest for one provider payload version.

    ``available_at`` is required evidence, not an estimate. If a provider does
    not publish a trustworthy timestamp, use the collector's first observed
    timestamp and set ``availability_basis`` to ``FIRST_OBSERVED_AT``.
    Historical data first downloaded today therefore cannot be treated as if it
    was available on the original game date.
    """

    provider: str
    dataset: str
    version: int
    source_uri: str
    terms_uri: str
    observed_at: datetime
    available_at: datetime
    availability_basis: AvailabilityBasis
    content_sha256: str
    is_fixture: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> SourceSnapshot:
        """Parse a JSON-compatible snapshot manifest with explicit timestamps."""
        fields = dict(data)
        for key in ("observed_at", "available_at"):
            fields[key] = _timestamp(fields.get(key), key).astimezone(timezone.utc)
        fields["availability_basis"] = AvailabilityBasis(fields["availability_basis"])
        return cls(**fields)

    def __post_init__(self) -> None:
        for field in ("provider", "dataset", "source_uri", "terms_uri"):
            _nonempty(getattr(self, field), field)
        if not isinstance(self.version, int) or isinstance(self.version, bool) or self.version < 1:
            raise ValueError("version must be a positive integer")
        if not isinstance(self.availability_basis, AvailabilityBasis):
            raise ValueError("availability_basis must be an AvailabilityBasis")
        if not isinstance(self.is_fixture, bool):
            raise ValueError("is_fixture must be a boolean")
        observed_at = _aware(self.observed_at, "observed_at")
        available_at = _aware(self.available_at, "available_at")
        if available_at > observed_at:
            raise ValueError("available_at cannot be later than observed_at")
        if self.availability_basis is AvailabilityBasis.FIRST_OBSERVED_AT:
            if available_at != observed_at:
                raise ValueError("first-observed availability must equal observed_at")
        if self.availability_basis is AvailabilityBasis.FIXTURE_DECLARED and not self.is_fixture:
            raise ValueError("fixture-declared availability requires is_fixture=True")
        if self.is_fixture and self.availability_basis is not AvailabilityBasis.FIXTURE_DECLARED:
            raise ValueError("fixtures must use fixture-declared availability")
        if self.is_fixture != self.source_uri.startswith("fixture://"):
            raise ValueError("fixture source_uri and is_fixture must agree")
        if not _SHA256.fullmatch(self.content_sha256):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")

    @property
    def snapshot_id(self) -> str:
        return _source_id(
            self.provider,
            self.dataset,
            f"v{self.version}",
            self.content_sha256[:16],
        )


@dataclass(frozen=True)
class NormalizedObservation:
    """One normalized, attributable game-level player statistic revision."""

    sport: str
    game_id: str
    player_id: str
    market: str
    game_start: datetime
    value: float
    source_record_id: str
    snapshot_id: str
    snapshot_version: int
    provider: str
    dataset: str
    source_uri: str
    terms_uri: str
    content_sha256: str
    observed_at: datetime
    available_at: datetime
    availability_basis: AvailabilityBasis
    is_fixture: bool

    def __post_init__(self) -> None:
        if self.sport not in {"NBA", "NFL", "MLB"}:
            raise ValueError("unsupported sport")
        for field in (
            "game_id",
            "player_id",
            "market",
            "source_record_id",
            "snapshot_id",
            "provider",
            "dataset",
            "source_uri",
            "terms_uri",
            "content_sha256",
        ):
            _nonempty(getattr(self, field), field)
        game_start = _aware(self.game_start, "game_start")
        observed_at = _aware(self.observed_at, "observed_at")
        available_at = _aware(self.available_at, "available_at")
        if available_at < game_start:
            raise ValueError("outcomes cannot be available before game_start")
        if available_at > observed_at:
            raise ValueError("available_at cannot be later than observed_at")
        if not _SHA256.fullmatch(self.content_sha256):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")
        if not isinstance(self.snapshot_version, int) or self.snapshot_version < 1:
            raise ValueError("snapshot_version must be positive")
        if not isinstance(self.availability_basis, AvailabilityBasis):
            raise ValueError("availability_basis must be an AvailabilityBasis")
        if not isinstance(self.is_fixture, bool):
            raise ValueError("is_fixture must be a boolean")
        if self.availability_basis is AvailabilityBasis.FIRST_OBSERVED_AT:
            if available_at != observed_at:
                raise ValueError("first-observed availability must equal observed_at")
        if self.availability_basis is AvailabilityBasis.FIXTURE_DECLARED:
            if not self.is_fixture:
                raise ValueError("fixture-declared availability requires a fixture")
        if self.is_fixture and self.availability_basis is not AvailabilityBasis.FIXTURE_DECLARED:
            raise ValueError("fixtures must use fixture-declared availability")
        if self.is_fixture != self.source_uri.startswith("fixture://"):
            raise ValueError("fixture source_uri and is_fixture must agree")
        expected_snapshot_id = _source_id(
            self.provider,
            self.dataset,
            f"v{self.snapshot_version}",
            self.content_sha256[:16],
        )
        if self.snapshot_id != expected_snapshot_id:
            raise ValueError("snapshot_id does not match its provenance")
        if not isfinite(self.value):
            raise ValueError("value must be finite")

    @property
    def logical_key(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.provider,
            self.dataset,
            self.sport,
            self.game_id,
            self.player_id,
            self.market,
        )

    @property
    def observation_id(self) -> str:
        raw = "|".join((*self.logical_key, self.snapshot_id, self.source_record_id))
        return sha256(raw.encode("utf-8")).hexdigest()

    def as_forecasting_observation(self) -> Observation:
        return Observation(
            sport=self.sport,
            game_id=self.game_id,
            player_id=self.player_id,
            market=self.market,
            game_start=self.game_start,
            available_at=self.available_at,
            value=self.value,
        )


def _observation(
    snapshot: SourceSnapshot,
    *,
    sport: str,
    raw_game_id: object,
    raw_player_id: object,
    market: str,
    game_start: datetime,
    value: float,
    source_record_id: str,
) -> NormalizedObservation:
    provider = snapshot.provider
    return NormalizedObservation(
        sport=sport,
        game_id=_source_id(sport.lower(), provider, "game", raw_game_id),
        player_id=_source_id(sport.lower(), provider, "player", raw_player_id),
        market=market,
        game_start=game_start,
        value=value,
        source_record_id=source_record_id,
        snapshot_id=snapshot.snapshot_id,
        snapshot_version=snapshot.version,
        provider=provider,
        dataset=snapshot.dataset,
        source_uri=snapshot.source_uri,
        terms_uri=snapshot.terms_uri,
        content_sha256=snapshot.content_sha256,
        observed_at=snapshot.observed_at,
        available_at=snapshot.available_at,
        availability_basis=snapshot.availability_basis,
        is_fixture=snapshot.is_fixture,
    )


class NbaGameLogAdapter:
    """Normalize authorized NBA player game-log payloads; performs no fetching."""

    PROVIDER = "nba_stats"
    DATASET = "player_game_logs"
    MARKETS = {
        "MIN": "minutes",
        "PTS": "points",
        "REB": "rebounds",
        "AST": "assists",
        "FG3M": "three_pointers_made",
        "STL": "steals",
        "BLK": "blocks",
        "TOV": "turnovers",
    }

    def normalize_final(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> list[NormalizedObservation]:
        """Return verified statistics only. Use ingest for versioned archive writes."""
        return list(self.ingest(snapshot, rows).observations)

    def ingest(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> IngestedSnapshot:
        """Verify final logs and retain only explicit nonparticipation corrections."""
        rows = tuple(rows)
        if sha256_rows(rows) != snapshot.content_sha256:
            raise ValueError("snapshot content digest does not match supplied rows")
        starts = {}
        for row in rows:
            if not isinstance(row, Mapping) or row.get("is_final") is not True:
                raise ValueError("NBA game logs require explicit final status")
            game_id = _identifier(row.get("GAME_ID"), "GAME_ID")
            start = _timestamp(row.get("GAME_START"), "GAME_START")
            if snapshot.available_at <= start:
                raise ValueError("final NBA logs must be available strictly after game start")
            if starts.setdefault(game_id, start) != start:
                raise ValueError("conflicting GAME_START values in NBA game logs")
        observations = self.normalize(snapshot, rows)
        inactive = {
            self._record_id(row) for row in rows if row.get("played") is False
        }
        return IngestedSnapshot(NbaGameLogSnapshot.bind(snapshot, inactive), tuple(observations))

    @classmethod
    def _record_id(cls, row: Mapping[str, Any]) -> str:
        return _source_id(cls.PROVIDER, cls.DATASET, row["GAME_ID"], row["PLAYER_ID"])

    def normalize(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> list[NormalizedObservation]:
        _require_snapshot(snapshot, self.PROVIDER, self.DATASET)
        output: list[NormalizedObservation] = []
        for row in _dedupe_rows(rows, ("GAME_ID", "PLAYER_ID")):
            minutes = _number(row.get("MIN"), "MIN")
            if "played" in row:
                if type(row["played"]) is not bool:
                    raise ValueError("played must be a boolean when supplied")
                if row["played"] and minutes <= 0:
                    raise ValueError("participating NBA players require positive minutes")
                if not row["played"] and any(
                    _number(row[field], field) != 0
                    for field in self.MARKETS if row.get(field) is not None
                ):
                    raise ValueError("inactive NBA players cannot have nonzero minutes or stats")
            if minutes <= 0:
                continue
            game_id = row["GAME_ID"]
            player_id = row["PLAYER_ID"]
            game_start = _timestamp(row.get("GAME_START"), "GAME_START")
            record_id = self._record_id(row)
            for field, market in self.MARKETS.items():
                if field not in row or row[field] is None:
                    continue
                output.append(
                    _observation(
                        snapshot,
                        sport="NBA",
                        raw_game_id=game_id,
                        raw_player_id=player_id,
                        market=market,
                        game_start=game_start,
                        value=_number(row[field], field),
                        source_record_id=record_id,
                    )
                )
        return sorted(output, key=lambda item: item.logical_key)


@dataclass(frozen=True, kw_only=True)
class _ParticipationSnapshot(SourceSnapshot):
    """Explicit inactivity evidence keyed by provider, dataset, game and player."""

    inactive_record_ids: tuple[str, ...]

    @classmethod
    def bind(cls, snapshot: SourceSnapshot, inactive: Iterable[str]) -> SourceSnapshot:
        """Keep the legacy manifest when no record needs retracting."""
        ids = tuple(sorted(inactive))
        if isinstance(snapshot, cls):
            if snapshot.inactive_record_ids != ids:
                raise ValueError("inactive record IDs disagree with supplied rows")
        elif ids:
            return cls(**vars(snapshot), inactive_record_ids=ids)
        return snapshot

    def __post_init__(self) -> None:
        super().__post_init__()
        ids = self.inactive_record_ids
        prefix = re.escape(_source_id(self.provider, self.dataset))
        pattern = re.compile(rf"{prefix}:[^:]+:[^:]+")
        if (not isinstance(ids, tuple) or not ids
                or any(not isinstance(key, str) or not pattern.fullmatch(key) for key in ids)
                or ids != tuple(sorted(set(ids)))):
            raise ValueError("expected a nonempty sorted tuple of unique inactive record IDs")


@dataclass(frozen=True)
class NbaGameLogSnapshot(_ParticipationSnapshot):
    def __post_init__(self) -> None:
        super().__post_init__()
        _require_snapshot(self, NbaGameLogAdapter.PROVIDER, NbaGameLogAdapter.DATASET)


@dataclass(frozen=True)
class NflversePlayerSnapshot(_ParticipationSnapshot):
    def __post_init__(self) -> None:
        super().__post_init__()
        _require_snapshot(self, NflverseAdapter.PROVIDER, NflverseAdapter.PLAYER_STATS)


@dataclass(frozen=True)
class MlbGameTotalsSnapshot(_ParticipationSnapshot):
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dataset != MlbGameTotalsAdapter.DATASET:
            raise ValueError(f"snapshot dataset must be {MlbGameTotalsAdapter.DATASET}")


class NflverseAdapter:
    """Normalize nflverse game-level stats or aggregate deduplicated play rows."""

    PROVIDER = "nflverse"
    PLAYER_STATS = "player_stats"
    PLAY_BY_PLAY = "play_by_play"
    PLAYER_MARKETS = {
        "completions": "completions",
        "attempts": "passing_attempts",
        "passing_yards": "passing_yards",
        "passing_tds": "passing_touchdowns",
        "passing_interceptions": "interceptions_thrown",
        "carries": "rushing_attempts",
        "rushing_yards": "rushing_yards",
        "rushing_tds": "rushing_touchdowns",
        "receptions": "receptions",
        "receiving_yards": "receiving_yards",
        "receiving_tds": "receiving_touchdowns",
        "targets": "targets",
    }

    @classmethod
    def player_record_id(cls, row: Mapping[str, Any]) -> str:
        return _source_id(cls.PROVIDER, cls.PLAYER_STATS, row["game_id"], row["player_id"])

    @staticmethod
    def _player_stat(value: object, field: str) -> float:
        parsed = _number(value, field)
        if field in ("attempts", "carries", "targets"):
            # A fractional CSV value can round to a whole number in float storage.
            try:
                exact = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError(f"{field} must be a nonnegative integer count") from exc
            if parsed < 0 or not parsed.is_integer() or exact != Decimal.from_float(parsed):
                raise ValueError(f"{field} must be a nonnegative integer count")
        return parsed

    def normalize_player_stats(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> list[NormalizedObservation]:
        _require_snapshot(snapshot, self.PROVIDER, self.PLAYER_STATS)
        output: list[NormalizedObservation] = []
        for row in _dedupe_rows(rows, ("game_id", "player_id")):
            if "played" in row and type(row["played"]) is not bool:
                raise ValueError("played must be a boolean when supplied")
            if row.get("played") is False:
                continue
            game_id = row["game_id"]
            player_id = row["player_id"]
            game_start = _timestamp(row.get("game_start"), "game_start")
            record_id = self.player_record_id(row)
            for field, market in self.PLAYER_MARKETS.items():
                if field not in row or row[field] is None:
                    continue
                output.append(
                    _observation(
                        snapshot,
                        sport="NFL",
                        raw_game_id=game_id,
                        raw_player_id=player_id,
                        market=market,
                        game_start=game_start,
                        value=self._player_stat(row[field], field),
                        source_record_id=record_id,
                    )
                )
        return sorted(output, key=lambda item: item.logical_key)

    def normalize_play_by_play(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> list[NormalizedObservation]:
        _require_snapshot(snapshot, self.PROVIDER, self.PLAY_BY_PLAY)
        totals: dict[tuple[str, str, str], dict[str, float | datetime]] = {}
        plays = _dedupe_rows(rows, ("game_id", "play_id"))

        def add(
            row: Mapping[str, Any], role: str, market: str, value: float
        ) -> None:
            player = row.get(f"{role}_player_id")
            if player in (None, ""):
                return
            game = _identifier(row.get("game_id"), "game_id")
            start = _timestamp(row.get("game_start"), "game_start")
            key = (game, str(player), market)
            bucket = totals.setdefault(key, {"value": 0.0, "game_start": start})
            if bucket["game_start"] != start:
                raise ValueError("conflicting game_start values in play-by-play")
            bucket["value"] = float(bucket["value"]) + value

        for row in plays:
            pass_attempt = _flag(row, "pass_attempt")
            complete_pass = _flag(row, "complete_pass")
            rush_attempt = _flag(row, "rush_attempt")
            interception = _flag(row, "interception")
            pass_touchdown = _flag(row, "pass_touchdown")
            rush_touchdown = _flag(row, "rush_touchdown")
            if pass_attempt:
                add(row, "passer", "passing_attempts", 1)
                add(row, "passer", "completions", int(complete_pass))
                add(
                    row,
                    "passer",
                    "passing_yards",
                    _number(row.get("passing_yards"), "passing_yards"),
                )
                add(row, "passer", "passing_touchdowns", int(pass_touchdown))
                add(row, "passer", "interceptions_thrown", int(interception))
                add(row, "receiver", "targets", 1)
                add(row, "receiver", "receptions", int(complete_pass))
                add(
                    row,
                    "receiver",
                    "receiving_yards",
                    _number(row.get("receiving_yards"), "receiving_yards"),
                )
                add(row, "receiver", "receiving_touchdowns", int(pass_touchdown))
            if rush_attempt:
                add(row, "rusher", "rushing_attempts", 1)
                add(
                    row,
                    "rusher",
                    "rushing_yards",
                    _number(row.get("rushing_yards"), "rushing_yards"),
                )
                add(row, "rusher", "rushing_touchdowns", int(rush_touchdown))

        output = []
        for (game_id, player_id, market), values in totals.items():
            output.append(
                _observation(
                    snapshot,
                    sport="NFL",
                    raw_game_id=game_id,
                    raw_player_id=player_id,
                    market=market,
                    game_start=values["game_start"],  # type: ignore[arg-type]
                    value=float(values["value"]),
                    source_record_id=_source_id(
                        snapshot.provider, snapshot.dataset, game_id, player_id
                    ),
                )
            )
        return sorted(output, key=lambda item: item.logical_key)


class MlbGameTotalsAdapter:
    """Normalize caller-mapped final box-score totals from an authorized source."""

    DATASET = "mlb_player_game_totals"
    MARKETS = (
        "plate_appearances", "hits", "total_bases", "home_runs", "batter_strikeouts",
        "walks", "batters_faced", "pitcher_strikeouts", "hits_allowed",
    )

    def normalize(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> list[NormalizedObservation]:
        """Return statistics only. Use ingest for versioned archive writes."""
        return list(self.ingest(snapshot, rows).observations)

    def ingest(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> IngestedSnapshot:
        """Bind explicit inactivity to the same verified version as the totals."""
        if snapshot.dataset != self.DATASET:
            raise ValueError(f"snapshot dataset must be {self.DATASET}")
        rows = tuple(rows)
        if sha256_rows(rows) != snapshot.content_sha256:
            raise ValueError("snapshot content digest does not match supplied rows")
        starts = {}
        output = []
        inactive = []
        for row in _dedupe_rows(rows, ("game_id", "player_id")):
            if row.get("is_final") is not True or type(row.get("played")) is not bool:
                raise ValueError("final game and explicit participation status required")

            game_id = _identifier(row["game_id"], "game_id")
            player_id = _identifier(row["player_id"], "player_id")
            start = _timestamp(row.get("game_start"), "game_start")
            if snapshot.available_at <= start:
                raise ValueError("final MLB totals must be available strictly after game_start")
            if starts.setdefault(game_id, start) != start:
                raise ValueError("conflicting game_start values in MLB totals")
            record_id = _source_id(snapshot.provider, snapshot.dataset, game_id, player_id)
            if not row["played"]:
                inactive.append(record_id)
                continue
            for market in self.MARKETS:
                if row.get(market) is None:
                    continue
                count = _number(row[market], market)
                if count < 0 or not count.is_integer():
                    raise ValueError(f"{market} must be a nonnegative integer count")
                output.append(_observation(
                    snapshot, sport="MLB", raw_game_id=game_id, raw_player_id=player_id,
                    market=market, game_start=start, value=count, source_record_id=record_id,
                ))
        snapshot = MlbGameTotalsSnapshot.bind(snapshot, inactive)
        return IngestedSnapshot(snapshot, tuple(sorted(output, key=lambda item: item.logical_key)))


class MlbStatcastAdapter:
    """Aggregate authorized Statcast pitch-event payloads; performs no fetching."""

    PROVIDER = "mlb_statcast"
    DATASET = "pitch_events"
    HIT_BASES = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
    STRIKEOUTS = {"strikeout", "strikeout_double_play"}
    WALKS = {"walk", "intent_walk"}

    def normalize(
        self, snapshot: SourceSnapshot, rows: Iterable[Mapping[str, Any]]
    ) -> list[NormalizedObservation]:
        _require_snapshot(snapshot, self.PROVIDER, self.DATASET)
        pitches = _dedupe_rows(rows, ("game_pk", "at_bat_number", "pitch_number"))
        totals: dict[tuple[str, str, str], dict[str, float | datetime]] = {}

        def add(
            row: Mapping[str, Any], role: str, market: str, value: float
        ) -> None:
            player = _identifier(row.get(role), role)
            game = _identifier(row.get("game_pk"), "game_pk")
            start = _timestamp(row.get("game_start"), "game_start")
            key = (game, player, market)
            bucket = totals.setdefault(key, {"value": 0.0, "game_start": start})
            if bucket["game_start"] != start:
                raise ValueError("conflicting game_start values in Statcast rows")
            bucket["value"] = float(bucket["value"]) + value

        for row in pitches:
            event_value = row.get("events")
            if event_value in (None, ""):
                continue
            event = _nonempty(event_value, "events").lower()
            bases = self.HIT_BASES.get(event, 0)
            is_hit = int(event in self.HIT_BASES)
            add(row, "batter", "hits", is_hit)
            add(row, "batter", "total_bases", bases)
            add(row, "batter", "home_runs", int(event == "home_run"))
            add(row, "batter", "batter_strikeouts", int(event in self.STRIKEOUTS))
            add(row, "batter", "walks", int(event in self.WALKS))
            add(row, "pitcher", "pitcher_strikeouts", int(event in self.STRIKEOUTS))
            add(row, "pitcher", "hits_allowed", is_hit)

        output = []
        for (game_id, player_id, market), values in totals.items():
            output.append(
                _observation(
                    snapshot,
                    sport="MLB",
                    raw_game_id=game_id,
                    raw_player_id=player_id,
                    market=market,
                    game_start=values["game_start"],  # type: ignore[arg-type]
                    value=float(values["value"]),
                    source_record_id=_source_id(
                        snapshot.provider, snapshot.dataset, game_id, player_id
                    ),
                )
            )
        return sorted(output, key=lambda item: item.logical_key)


def _require_snapshot(snapshot: SourceSnapshot, provider: str, dataset: str) -> None:
    if snapshot.provider != provider or snapshot.dataset != dataset:
        raise ValueError(
            f"snapshot must identify {provider}/{dataset}, got "
            f"{snapshot.provider}/{snapshot.dataset}"
        )


@dataclass(frozen=True)
class IngestedSnapshot:
    manifest: SourceSnapshot
    observations: tuple[NormalizedObservation, ...]


def _ledger_record(record: SourceSnapshot | NormalizedObservation) -> dict[str, object]:
    return {
        name: value.astimezone(timezone.utc) if isinstance(value, datetime) else value
        for name, value in vars(record).items()
    }


class SnapshotLedger:
    """Small append-only ledger suitable for tests and a future storage port."""

    def __init__(self) -> None:
        self._entries: list[IngestedSnapshot] = []

    @property
    def entries(self) -> tuple[IngestedSnapshot, ...]:
        return tuple(self._entries)

    def append(
        self,
        snapshot: SourceSnapshot,
        observations: Iterable[NormalizedObservation],
    ) -> bool:
        batch = tuple(sorted(observations, key=lambda item: item.observation_id))
        if isinstance(snapshot, _ParticipationSnapshot):
            inactive = set(snapshot.inactive_record_ids)
            if any(row.source_record_id in inactive for row in batch):
                raise ValueError("inactive player-game cannot also have observations")
        available_at = snapshot.available_at.astimezone(timezone.utc)
        manifest_provenance = (
            snapshot.snapshot_id,
            snapshot.version,
            snapshot.provider,
            snapshot.dataset,
            snapshot.source_uri,
            snapshot.terms_uri,
            snapshot.content_sha256,
            snapshot.observed_at.astimezone(timezone.utc),
            available_at,
            snapshot.availability_basis,
            snapshot.is_fixture,
        )
        for row in batch:
            provenance = (
                row.snapshot_id,
                row.snapshot_version,
                row.provider,
                row.dataset,
                row.source_uri,
                row.terms_uri,
                row.content_sha256,
                row.observed_at.astimezone(timezone.utc),
                row.available_at.astimezone(timezone.utc),
                row.availability_basis,
                row.is_fixture,
            )
            if provenance != manifest_provenance:
                raise ValueError(
                    "every observation must match the appended snapshot provenance"
                )
        identities = [row.observation_id for row in batch]
        if len(identities) != len(set(identities)):
            raise ValueError("duplicate normalized observations in snapshot")
        logical_keys = [row.logical_key for row in batch]
        if len(logical_keys) != len(set(logical_keys)):
            raise ValueError("conflicting normalized observations in snapshot")

        stream = [
            entry
            for entry in self._entries
            if (entry.manifest.provider, entry.manifest.dataset)
            == (snapshot.provider, snapshot.dataset)
        ]
        same_version = [
            entry for entry in stream if entry.manifest.version == snapshot.version
        ]
        if same_version:
            existing = same_version[0]
            if (_ledger_record(existing.manifest) == _ledger_record(snapshot)
                    and tuple(map(_ledger_record, existing.observations)) == tuple(map(_ledger_record, batch))):
                return False
            raise ValueError("snapshot versions are immutable")
        if stream:
            latest = max(stream, key=lambda entry: entry.manifest.version).manifest
            if snapshot.version <= latest.version:
                raise ValueError("snapshot versions must append in increasing order")
            if available_at < latest.available_at.astimezone(timezone.utc):
                raise ValueError("new snapshot availability cannot move backwards")

        self._entries.append(IngestedSnapshot(snapshot, batch))
        return True

    def point_in_time(
        self,
        *,
        as_of: datetime,
        provider: str,
        dataset: str,
        include_fixtures: bool = False,
    ) -> list[NormalizedObservation]:
        """Select the latest revision strictly available before ``as_of``."""
        return next(self.point_in_time_many(
            cutoffs=(as_of,), provider=provider, dataset=dataset,
            include_fixtures=include_fixtures,
        ))

    def point_in_time_many(
        self, *, cutoffs: Iterable[datetime], provider: str, dataset: str,
        include_fixtures: bool = False,
    ) -> Iterator[list[NormalizedObservation]]:
        """Replay a stream once for ascending cutoffs, yielding independent views."""
        cutoffs = tuple(_aware(cutoff, "as_of") for cutoff in cutoffs)
        if any(earlier > later for earlier, later in zip(cutoffs, cutoffs[1:])):
            raise ValueError("cutoffs must be in ascending order")
        entries = iter(sorted(
            (entry for entry in self._entries
             if (entry.manifest.provider, entry.manifest.dataset) == (provider, dataset)
             and (include_fixtures or not entry.manifest.is_fixture)),
            key=lambda entry: (
                entry.manifest.available_at.astimezone(timezone.utc), entry.manifest.version,
            ),
        ))
        pending = next(entries, None)
        selected: dict[
            tuple[str, str, str, str, str, str], NormalizedObservation
        ] = {}
        for cutoff in cutoffs:
            while (pending is not None
                   and pending.manifest.available_at.astimezone(timezone.utc) < cutoff):
                manifest = pending.manifest
                if isinstance(manifest, _ParticipationSnapshot):
                    # One source record covers every market for that player-game.
                    inactive = set(manifest.inactive_record_ids)
                    selected = {
                        key: row for key, row in selected.items()
                        if row.is_fixture != manifest.is_fixture or row.source_record_id not in inactive
                    }
                selected.update((row.logical_key, row) for row in pending.observations)
                pending = next(entries, None)
            yield sorted(selected.values(), key=lambda item: item.logical_key)


def sha256_rows(rows: Iterable[Mapping[str, Any]]) -> str:
    """Digest a provider payload's rows for an immutable snapshot manifest."""

    canonical = json.dumps(
        list(rows), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(canonical.encode("utf-8")).hexdigest()
