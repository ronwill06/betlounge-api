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
# store.append_player_prop_capture(validated_quote_capture)
# captures = store.player_prop_captures_before(
#     source=validated_quote_capture.manifest.provider, as_of=decision_time)
```

The store uses the existing manifest and observation validators. Versions
are immutable, exact retries are idempotent, availability cannot move
backward within a stream, and writes are atomic. Real and synthetic streams
are independent; the default query returns only real observations and the
fixture option returns only fixtures. A query exposes only revisions
available strictly before its explicit timezone-aware cutoff.

Validated paired player-prop captures can share the same private database.
The store keeps their source manifest, paired prices, exact availability and
settlement-rules reference together. Capture versions are immutable, exact
retries are idempotent, and real and fixture captures remain isolated. The
strict cutoff excludes a capture at the decision time. Flatten the returned
capture quotes and pass them to the existing market benchmark or paper replay,
which applies its own exact-line and maximum-age checks.

This is a local research ledger, not a tamper-proof archive. Point-in-time
queries replay the selected stream in memory, so indexing individual
observations and incremental feature computation remain future scaling
work. The player-prop audits decode each selected stream once and advance
its visible revisions across chronological decision cutoffs, grouping the
visible rows by player and market before forecasting. Store only data that
you are licensed to retain. Do not put provider payloads, credentials or
databases in GitHub.

No live data collection or training is introduced. The stored captures still
depend on caller-verified source authorization, timestamps, player and game
mapping, and settlement rules. A private database preserves supplied evidence
but does not establish its truth.
Run `python -m pytest tests/test_player_snapshot_store.py` and the full suite
before merging.
