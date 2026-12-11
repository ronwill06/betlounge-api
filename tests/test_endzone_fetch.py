from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from urllib.error import HTTPError

import pytest

from app import endzone_fetch
from app.historical_ingestion import sha256_rows


GAME = "2025_01_KC_LAC"
BOOK = "example-book"
KEY = "test-key-only"


def arguments(output):
    return ["--game-id", GAME, "--bookmaker", BOOK, "--output", str(output)]


def payload():
    return {"data": {"snapshot_type": "closing", "games": 1, "props": [{
        "game_id": GAME, "bookmaker": BOOK, "market": "player_pass_yds",
        "gsis_id": "00-0000001", "line": 245.5, "over_odds": -110, "under_odds": -110,
    }]}}


@pytest.mark.parametrize("market", [None, "player_rush_yds"])
def test_download_writes_original_response_privately(tmp_path, monkeypatch, capsys, market):
    monkeypatch.setenv("ENDZONEAPI_API_KEY", KEY)
    data = payload()
    expected_market = market or "player_pass_yds"
    data["data"]["props"][0]["market"] = expected_market
    raw = json.dumps(data, indent=2).encode() + b"\n"
    calls = []

    class Opener:
        def open(self, request, *, timeout):
            calls.append(request)
            assert timeout == 30
            assert request.full_url == endzone_fetch.ENDPOINT
            assert request.method == "POST"
            assert request.get_header("X-api-key") == KEY
            assert json.loads(request.data) == {
                "game_id": GAME, "bookmaker": BOOK, "market": expected_market,
                "snapshot_type": "closing",
            }
            return BytesIO(raw)

    def opener(handler):
        assert handler.redirect_request(None, None, 302, "", {}, "https://example.invalid") is None
        return Opener()

    monkeypatch.setattr(endzone_fetch, "build_opener", opener)
    output = tmp_path / "response.json"
    argv = arguments(output)
    if market is not None:
        argv.extend(["--market-key", market])
    assert endzone_fetch.main(argv) == 0
    stderr_stdout = capsys.readouterr()
    result = json.loads(stderr_stdout.out)
    assert result["rows"] == 1 and result["snapshot_sha256"] == sha256_rows([data])
    assert datetime.fromisoformat(result["observed_at"]).utcoffset().total_seconds() == 0
    assert KEY not in stderr_stdout.out
    assert output.read_bytes() == raw
    assert output.stat().st_mode & 0o777 == 0o600
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("problem", ["missing-key", "file-exists", "no-directory"])
def test_invalid_local_inputs_make_no_api_request(tmp_path, monkeypatch, capsys, problem):
    monkeypatch.setenv("ENDZONEAPI_API_KEY", KEY)
    output = tmp_path / "response.json"
    if problem == "missing-key":
        monkeypatch.delenv("ENDZONEAPI_API_KEY")
    elif problem == "file-exists":
        output.write_bytes(b"keep")
    else:
        output = tmp_path / "absent" / output.name

    def fail(*args):
        pytest.fail("made a request with invalid local inputs")

    monkeypatch.setattr(endzone_fetch, "build_opener", fail)
    with pytest.raises(SystemExit) as exc:
        endzone_fetch.main(arguments(output))
    assert exc.value.code == 1
    assert KEY not in capsys.readouterr().err
    if problem == "file-exists":
        assert output.read_bytes() == b"keep"
    else:
        assert not output.exists()


@pytest.mark.parametrize("problem", ["rejected-key", "wrong-book", "wrong-market", "non-json"])
def test_provider_failures_do_not_publish_output(tmp_path, monkeypatch, capsys, problem):
    monkeypatch.setenv("ENDZONEAPI_API_KEY", KEY)
    data = payload()
    if problem == "wrong-book":
        data["data"]["props"][0]["bookmaker"] = "wrong-book"
    if problem == "wrong-market":
        data["data"]["props"][0]["market"] = "player_rush_yds"

    class Opener:
        def open(self, request, *, timeout):
            if problem == "rejected-key":
                raise HTTPError(request.full_url, 401, KEY, {}, None)
            if problem == "non-json":
                return BytesIO(KEY.encode())
            return BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(endzone_fetch, "build_opener", lambda handler: Opener())
    output = tmp_path / "response.json"
    with pytest.raises(SystemExit) as exc:
        endzone_fetch.main(arguments(output))
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert KEY not in error
    expected = "HTTP 401" if problem == "rejected-key" else "download failed"
    assert expected in error
    assert not output.exists()


@pytest.mark.parametrize("problem", [None, "expired", "arrived-at-cutoff",
                                     "kickoff-before-cutoff", "provider-time-in-future"])
def test_prospective_download_requires_observation_before_cutoff(
    tmp_path, monkeypatch, capsys, problem,
):
    monkeypatch.setenv("ENDZONEAPI_API_KEY", KEY)
    cutoff = datetime(2030, 1, 1, 17, tzinfo=timezone.utc)
    started = cutoff if problem == "expired" else cutoff - timedelta(seconds=10)
    observed = cutoff if problem == "arrived-at-cutoff" else cutoff - timedelta(seconds=1)
    kickoff = cutoff + timedelta(minutes=60)
    if problem == "kickoff-before-cutoff":
        kickoff = cutoff - timedelta(seconds=1)
    quoted = cutoff if problem == "provider-time-in-future" else cutoff - timedelta(minutes=5)
    instants = iter((started, observed))

    class Clock:
        @staticmethod
        def now(tz):
            assert tz == timezone.utc
            return next(instants)

    monkeypatch.setattr(endzone_fetch, "datetime", Clock)
    data = payload()
    data["data"]["props"][0].update(
        scheduled_start=kickoff.isoformat(), captured_at=quoted.isoformat(),
    )
    calls = []

    class Opener:
        def open(self, request, *, timeout):
            calls.append(request)
            return BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(endzone_fetch, "build_opener", lambda handler: Opener())
    output = tmp_path / "prospective.json"
    args = [*arguments(output), "--decision-cutoff", cutoff.isoformat()]
    if problem is None:
        assert endzone_fetch.main(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["observed_at"] == observed.isoformat()
        assert report["decision_cutoff"] == cutoff.isoformat()
        assert output.exists()
    else:
        with pytest.raises(SystemExit) as exc:
            endzone_fetch.main(args)
        assert exc.value.code == 1
        assert not output.exists()
        assert KEY not in capsys.readouterr().err
    assert len(calls) == (0 if problem == "expired" else 1)
