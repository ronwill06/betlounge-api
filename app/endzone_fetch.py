"""Download one EndzoneAPI NFL yardage response to a private file."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .endzone_player_props import DEFAULT_MARKET, ENDZONE_MARKETS
from .historical_ingestion import _nonempty, sha256_rows


ENDPOINT = "https://mcp.endzoneapi.com/v1/get_player_props"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    """Keep the API key on the configured host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download_snapshot(
    *, game_id: str, bookmaker: str, output: Path, api_key: str,
    market_key: str = DEFAULT_MARKET,
) -> dict:
    game_id = _nonempty(game_id, "game ID")
    bookmaker = _nonempty(bookmaker, "bookmaker")
    if market_key not in ENDZONE_MARKETS:
        raise ValueError("unsupported EndzoneAPI market")
    if output.exists() or output.is_symlink():
        raise FileExistsError("use a new output file")
    if not output.parent.is_dir():
        raise ValueError("output directory must already exist")
    selection = {"game_id": game_id, "market": market_key, "bookmaker": bookmaker}
    request = Request(
        ENDPOINT,
        data=json.dumps({**selection, "snapshot_type": "closing"}).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-api-key": api_key},
        method="POST",
    )
    with build_opener(_NoRedirect()).open(request, timeout=30) as response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        observed_at = datetime.now(timezone.utc)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("EndzoneAPI response exceeds size limit")
    snapshot = json.loads(raw)
    data = snapshot.get("data") if isinstance(snapshot, dict) else None
    if (not isinstance(data, dict) or data.get("snapshot_type") != "closing"
            or type(data.get("games")) is not int or data["games"] != 1
            or not isinstance(data.get("props"), list) or not data["props"]
            or any(not isinstance(row, dict)
                   or any(row.get(key) != expected for key, expected in selection.items())
                   for row in data["props"])):
        raise ValueError("expected closing props for the requested game, market and book")
    digest = sha256_rows([snapshot])
    with NamedTemporaryFile(dir=output.parent) as temporary:
        temporary.write(raw)
        temporary.flush()
        os.link(temporary.name, output)
    return {
        "observed_at": observed_at.isoformat(),
        "snapshot_sha256": digest,
        "rows": len(data["props"]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--bookmaker", required=True)
    parser.add_argument("--market-key", choices=ENDZONE_MARKETS, default=DEFAULT_MARKET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    key = os.environ.get("ENDZONEAPI_API_KEY", "").strip()
    if not key:
        parser.exit(1, "Set ENDZONEAPI_API_KEY in this shell before downloading.\n")
    try:
        result = download_snapshot(
            game_id=args.game_id, bookmaker=args.bookmaker, output=args.output, api_key=key,
            market_key=args.market_key,
        )
    except HTTPError as exc:
        parser.exit(1, f"EndzoneAPI returned HTTP {exc.code}.\n")
    except FileExistsError:
        parser.exit(1, "Choose a new output file.\n")
    except (OSError, ValueError):
        parser.exit(1, "EndzoneAPI download failed. Check the game, book, network and output directory.\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
