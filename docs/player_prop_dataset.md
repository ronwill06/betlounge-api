# Chronological player-prop training datasets

This offline milestone connects the existing private player snapshot ledger
and rolling feature builder to future opportunity/efficiency model training.
It does not fit a model or collect live data.

Use `PlayerDecision` to supply one pregame decision per player/game for one
sport, provider, dataset, market and data mode. Include the stable normalized
game/player IDs, target start, decision time, schedule availability time and
evidence reference. Schedule evidence must strictly precede the decision.
Fixture evidence uses fixture://. The caller must independently verify
schedule and player identity evidence; timestamps alone are not proof.
Do not construct decisions retrospectively from final-only game records.

```python
from app.player_prop_dataset import build_chronological_datasets

# store: existing PlayerSnapshotStore
# decisions: validated PlayerDecision records
# train_cutoff and labels_as_of: timezone-aware datetimes
datasets = build_chronological_datasets(
    store, decisions, train_cutoff=train_cutoff,
    labels_as_of=labels_as_of, include_fixtures=False,
)
```

The training partition uses decisions strictly before train_cutoff and only
label revisions strictly visible before train_cutoff. The holdout uses later
decisions and a separate, later label cutoff. Both partitions replay historical
features at each original decision. No game may straddle the split across
different players. No hyperparameters or model preprocessing are fitted here.

Each row keeps the original decision, versioned pregame feature vector, full
normalized outcome and optional opportunity observations (including manifest
identifiers and availability evidence), and the partition label cutoff.
Efficiency labels divide the observed outcome by a positive observed
opportunity; paired availability is the later of the two observation times.
Missing denominators and explicit zero denominators are counted separately.
No label is manufactured for absent games or participation. The reports
also count decisions without visible outcomes and incompatible schedules.
For opportunity-only markets, no second denominator is expected.

Train and test labels can still reflect incomplete reporting or selection
bias. A later correction may change holdout labels but cannot change the
earlier training label view. The underlying ledger assumes append-only
stream versions and does not yet support tombstones for retracted rows.
Features are summarized and versioned, not a per-feature provenance manifest.
Use a stable snapshot ledger during dataset construction, verified complete
final stats, and an explicit pregame decision universe. This is not a
market settlement or injury/DNP model.

Defaults of 20 historical games and five recent games are inherited from
the prior feature milestone. MLB plate appearances and batters faced remain
unavailable in the current normalization adapter. No opportunity labels
are invented for them.

Next: implement and compare offline outcome/volume and conditional
efficiency baselines, beginning with supported NBA/NFL observations, and
fill authorized MLB opportunity data gaps. Evaluate uncertainty and
calibration on chronological unseen data before production integration.

Run `python -m pytest tests/test_player_prop_dataset.py` and the full suite.
No API requests, secrets, live forecasts, deployment or trades are included.
