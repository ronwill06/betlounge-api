"""CBBD /games capture adapter for the point-in-time NCAAB research baseline.

No API keys or provider payloads belong in the public repository. Availability
is first observed, not an inferred historical publication timestamp.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Iterable, Mapping
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .ncaab_forecasting import Game, FinalResult

GAMES_URL = "https://api.collegebasketballdata.com/games"
MAX_ROWS = 3000
MAX_BYTES = 16 * 1024 * 1024
STATUSES = {"scheduled", "in_progress", "final", "postponed", "cancelled"}


def _aware(t: datetime) -> datetime:
    if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return t.astimezone(timezone.utc)


def _positive_id(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("positive provider ID required")
    return value


@dataclass(frozen=True)
class Snapshot:
    game_id: str
    season: int
    home_id: str
    away_id: str
    start: datetime
    observed_at: datetime
    neutral_site: bool
    status: str
    home_points: int | None
    away_points: int | None
    digest: str
    is_fixture: bool

    @property
    def identity(self) -> tuple:
        return self.season, self.home_id, self.away_id, self.start, self.neutral_site


def normalize_games(payload: object, *, observed_at: datetime,
                    d1_teams: Mapping[int, set[int]], is_fixture: bool = False
                    ) -> tuple[Snapshot, ...]:
    """Normalize a captured response; membership must be independently verified.

    Passing a historical response with today's observation time is allowed,
    but does not create pregame evidence for earlier games. This function
    cannot attest the truth of caller-provided archived capture timestamps.
    """
    at = _aware(observed_at)
    if type(is_fixture) is not bool:
        raise ValueError("invalid fixture flag")
    if not isinstance(payload, list) or len(payload) >= MAX_ROWS:
        raise ValueError("expected an array below provider cap; use smaller date slices")
    normalized = {}
    namespace = "fixture:cbbd" if is_fixture else "cbbd"
    for row in payload:
        if not isinstance(row, dict):
            raise ValueError("invalid game object")
        season = row.get("season")
        if type(season) is not int or not 1900 <= season <= 2200 or season not in d1_teams:
            raise ValueError("season-specific Division I membership required")
        home = _positive_id(row.get("homeTeamId"))
        away = _positive_id(row.get("awayTeamId"))
        if home == away:
            raise ValueError("same team on both sides")
        if home not in d1_teams[season] or away not in d1_teams[season]:
            continue
        status = row.get("status")
        if status not in STATUSES:
            raise ValueError("unknown game status")
        if type(row.get("startTimeTbd")) is not bool or type(row.get("neutralSite")) is not bool:
            raise ValueError("missing schedule flags")
        if row["startTimeTbd"]:
            continue
        start = _aware(datetime.fromisoformat(row["startDate"].replace("Z", "+00:00")))
        hp = ap = None
        if status == "final":
            hp, ap = row.get("homePoints"), row.get("awayPoints")
            if (type(hp) is not int or type(ap) is not int or min(hp, ap) < 0
                    or hp == ap or at <= start):
                raise ValueError("invalid completed score or capture time")
        game_id = f"{namespace}:{_positive_id(row.get('id'))}"
        snap = Snapshot(
            game_id, season, f"{namespace}:{home}", f"{namespace}:{away}",
            start, at, row["neutralSite"], status, hp, ap,
            sha256(json.dumps(row, sort_keys=True, separators=(",", ":"),
                              allow_nan=False).encode()).hexdigest(), is_fixture,
        )
        old = normalized.setdefault(game_id, snap)
        if old != snap:
            raise ValueError("conflicting duplicate game in one capture")
    return tuple(normalized.values())


@dataclass(frozen=True)
class MaterializedHistory:
    games: tuple[Game, ...]
    finals: tuple[FinalResult, ...]
    missing_pregame_schedule: int
    quarantined_games: int


def materialize(snapshots: Iterable[Snapshot], *, as_of: datetime,
                include_fixtures: bool = False) -> MaterializedHistory:
    """Replay captured records, excluding later observations and changed identities.

    Postponements, cancellations and changed identities are quarantined rather
    than silently reconciling schedule revisions. Same-time conflicts fail closed.
    """
    cutoff = _aware(as_of)
    grouped: dict[str, dict[datetime, Snapshot]] = {}
    for s in snapshots:
        if s.is_fixture != include_fixtures:
            continue
        observed_at = _aware(s.observed_at)
        if observed_at >= cutoff:
            continue
        start = _aware(s.start)
        # Use the same instants for deduplication, identity checks and replay ordering.
        if observed_at is not s.observed_at or start is not s.start:
            s = replace(s, observed_at=observed_at, start=start)
        revisions = grouped.setdefault(s.game_id, {})
        if revisions.setdefault(observed_at, s) != s:
            raise ValueError("conflicting same-time snapshot")
    games, finals = [], []
    missing = quarantined = 0
    for game_id, revisions in sorted(grouped.items()):
        rows = sorted(revisions.values(), key=lambda s: s.observed_at)
        first = rows[0]
        if (any(s.identity != first.identity for s in rows)
                or any(s.status in {"cancelled", "postponed"} for s in rows)):
            quarantined += 1
            continue
        pregame = next((s for s in rows
                        if s.status == "scheduled" and s.observed_at < s.start), None)
        if pregame is None:
            missing += 1
            continue
        game = Game(game_id, first.season, first.home_id, first.away_id,
                    first.start, pregame.observed_at, first.neutral_site, first.is_fixture)
        games.append(game)
        for row in rows:
            if row.status == "final":
                finals.append(FinalResult(
                    game, row.home_points, row.away_points, row.observed_at,
                    "fixture://cbbd/games" if row.is_fixture else GAMES_URL,
                    f"first-observed capture; sha256={row.digest}",
                ))
    return MaterializedHistory(tuple(games), tuple(finals), missing, quarantined)


def fetch_games(*, api_key: str, season: int, start: datetime, end: datetime,
                d1_teams: Mapping[int, set[int]], timeout: float = 30
                ) -> tuple[Snapshot, ...]:
    """Fetch one bounded authorized slice. No automatic retries or key logging."""
    start, end = _aware(start), _aware(end)
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("server-side API key required")
    if type(season) is not int or season not in d1_teams:
        raise ValueError("season-specific Division I membership required")
    if not start < end or (end - start).days > 31:
        raise ValueError("use a date slice no longer than 31 days")
    query = urlencode({"season": season, "startDateRange": start.isoformat(),
                       "endDateRange": end.isoformat()})
    request = Request(f"{GAMES_URL}?{query}", headers={
        "Authorization": f"Bearer {api_key}", "Accept": "application/json",
    })
    # Reject redirects before credentials could leave the intended endpoint.
    from urllib.request import HTTPRedirectHandler, build_opener
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        raw = response.read(MAX_BYTES + 1)
    observed_at = datetime.now(timezone.utc)
    if len(raw) > MAX_BYTES:
        raise ValueError("response too large; use smaller date slices")
    payload = json.loads(raw)
    if not isinstance(payload, list) or any(
        not isinstance(row, dict) or row.get("season") != season for row in payload
    ):
        raise ValueError("unexpected response season or shape")
    return normalize_games(payload, observed_at=observed_at, d1_teams=d1_teams)
