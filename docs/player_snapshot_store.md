# Player-stat snapshot persistence

The normalized NBA, NFL and MLB observations produced by the historical
ingestion adapters can now be retained across process restarts using
`app.player_snapshot_store.PlayerSnapshotStore`.

Use a private directory outside the repository (mode 0700) and a private
database file (mode 0600). For example, on a Unix-like development machine:

```python
from pathlib import Path
from app.player_snapshot_store import PlayerSnapshotStore

store = PlayerSnapshotStore(
    Path.home() / ".betlounge-private" / "player_stats.sqlite3"
)
# Once you have an authorized, validated manifest and normalized observations:
# store.append(manifest, observations)
# rows = store.point_in_time(provider=manifest.provider,
#                            dataset=manifest.dataset, as_of=decision_time)
```

The store uses the existing manifest and observation validators. Versions
are immutable, exact retries are idempotent, availability cannot move
backward within a stream, and writes are atomic. Real and synthetic streams
are independent; the default query returns only real observations and the
fixture option returns only fixtures. A query exposes only revisions
available strictly before its explicit timezone-aware cutoff.

This is a local research ledger, not a tamper-proof archive. Point-in-time
queries replay the selected stream in memory, so indexing individual
observations and incremental feature computation remain future scaling
work. Store only data that you are licensed to retain. Do not put provider
payloads, credentials or databases in GitHub.

No live data collection or training is introduced. Next steps are
point-in-time player feature datasets, opportunity and efficiency baselines,
and held-out comparison against the existing empirical forecast.
Run `python -m pytest tests/test_player_snapshot_store.py` and the full suite
before merging.
