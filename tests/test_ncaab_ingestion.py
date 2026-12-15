from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app.ncaab_ingestion import materialize, normalize_games
from app.ncaab_forecasting import forecast

TIP = datetime(2025, 1, 10, 20, tzinfo=timezone.utc)
D1 = {2025: {10, 20, 30}}


def payload(**overrides):
    return dict(id=1, season=2025, homeTeamId=10, awayTeamId=20,
                startDate=TIP.isoformat(), startTimeTbd=False,
                neutralSite=False, status="scheduled", homePoints=None,
                awayPoints=None, **{}) | overrides


def capture(row, at, fixture=True):
    return normalize_games([row], observed_at=at, d1_teams=D1, is_fixture=fixture)


def test_two_captures_materialize_and_preserve_source_evidence():
    schedule = capture(payload(), TIP - timedelta(days=1))
    final = capture(payload(status="final", homePoints=77, awayPoints=70),
                    TIP + timedelta(hours=3))
    before = materialize(schedule + final, as_of=TIP, include_fixtures=True)
    assert len(before.games) == 1
    assert not before.finals
    assert forecast(before.finals, before.games[0], as_of=TIP,
                    include_fixtures=True).historical_games == 0
    after = materialize(schedule + final, as_of=TIP + timedelta(days=1),
                        include_fixtures=True)
    assert len(after.finals) == 1
    assert after.finals[0].home_won
    assert after.finals[0].available_at == TIP + timedelta(hours=3)
    assert "sha256=" in after.finals[0].availability_evidence


def test_backfilled_final_cannot_invent_pregame_schedule():
    final = capture(payload(status="final", homePoints=77, awayPoints=70),
                    TIP + timedelta(days=100))
    h = materialize(final, as_of=TIP + timedelta(days=101), include_fixtures=True)
    assert not h.games and not h.finals
    assert h.missing_pregame_schedule == 1


def test_conflicts_and_duplicates():
    at = TIP - timedelta(days=1)
    x = capture(payload(), at)
    assert len(materialize(x + x, as_of=TIP, include_fixtures=True).games) == 1
    with pytest.raises(ValueError, match="conflicting"):
        materialize(x + capture(payload(neutralSite=True), at), as_of=TIP,
                    include_fixtures=True)


def test_canceled_or_changed_identity_quarantined_only_after_observation():
    schedule = capture(payload(), TIP - timedelta(days=2))
    canceled = capture(payload(status="cancelled"), TIP - timedelta(days=1))
    assert len(materialize(schedule + canceled, as_of=TIP - timedelta(days=1),
                           include_fixtures=True).games) == 1
    h = materialize(schedule + canceled, as_of=TIP, include_fixtures=True)
    assert h.quarantined_games == 1 and not h.games


def test_replay_distinguishes_observations_in_repeated_local_hour():
    first = datetime(2025, 11, 2, 1, 45, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    tip = second.replace(minute=55)
    schedule, = capture(payload(startDate=tip.isoformat()), first)
    cancelled, = capture(payload(startDate=tip.isoformat(), status="cancelled"), second)
    history = [replace(cancelled, observed_at=second), replace(schedule, observed_at=first)]

    before = materialize(history, as_of=second, include_fixtures=True)
    game, = before.games
    assert game.schedule_available_at.astimezone(timezone.utc) == first.astimezone(timezone.utc)
    after = materialize(history, as_of=tip, include_fixtures=True)
    assert after.games == () and after.quarantined_games == 1


def test_pregame_schedule_compares_tipoff_and_observation_as_instants():
    first = datetime(2025, 11, 2, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    early_capture = first.replace(minute=40)
    late_capture = second.replace(minute=20)
    valid, = capture(payload(startDate=second.isoformat()), early_capture)
    late, = capture(payload(id=2, startDate=first.isoformat()), late_capture)
    history = [replace(valid, start=second, observed_at=early_capture),
               replace(late, start=first, observed_at=late_capture)]

    replay = materialize(history, as_of=second, include_fixtures=True)
    assert [game.game_id for game in replay.games] == [valid.game_id]
    assert replay.missing_pregame_schedule == 1


def test_replay_deduplicates_equivalent_timezone_representations():
    first = datetime(2025, 11, 2, 1, 10, tzinfo=ZoneInfo("America/Los_Angeles"))
    second = first.replace(fold=1)
    original, = capture(payload(startDate=second.isoformat()), first)
    equivalent = replace(original, start=second, observed_at=first)
    options = dict(as_of=second, include_fixtures=True)
    replay = materialize([equivalent, original], **options)
    assert len(replay.games) == 1
    with pytest.raises(ValueError, match="conflicting same-time snapshot"):
        materialize([original, replace(equivalent, digest="0" * 64)], **options)


def test_fixture_isolation_and_d1_filter():
    x = capture(payload(), TIP - timedelta(days=1))
    assert not materialize(x, as_of=TIP).games
    assert not capture(payload(awayTeamId=999), TIP - timedelta(days=1))
    assert not capture(payload(startTimeTbd=True), TIP - timedelta(days=1))


def test_rejects_missing_membership_invalid_score_and_cap():
    with pytest.raises(ValueError, match="membership"):
        normalize_games([payload()], observed_at=TIP, d1_teams={})
    with pytest.raises(ValueError, match="score"):
        capture(payload(status="final", homePoints=70, awayPoints=70),
                TIP + timedelta(hours=3))
    with pytest.raises(ValueError, match="cap"):
        normalize_games([payload()] * 3000, observed_at=TIP, d1_teams=D1)


def test_final_revisions_visible_at_correct_cutoff():
    schedule = capture(payload(), TIP - timedelta(days=1))
    first = capture(payload(status="final", homePoints=77, awayPoints=70),
                    TIP + timedelta(hours=3))
    correction = capture(payload(status="final", homePoints=68, awayPoints=70),
                         TIP + timedelta(days=1))
    h = materialize(schedule + first + correction,
                    as_of=TIP + timedelta(days=1), include_fixtures=True)
    assert len(h.finals) == 1 and h.finals[0].home_won
    h = materialize(schedule + first + correction,
                    as_of=TIP + timedelta(days=2), include_fixtures=True)
    assert len(h.finals) == 2 and not h.finals[-1].home_won
