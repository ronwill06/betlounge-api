# Historical player-stat ingestion foundation

This is an offline research boundary, not a live feed, production pipeline, or
wagering integration. `app/historical_ingestion.py` normalizes payloads that a
caller is already authorized to use. It does not make network requests.

## Source and terms review

Reviewed 2026-12-11. This is an engineering access decision, not legal advice.
Terms can change and must be checked again before adding any fetcher.

| Source | Public terms and coverage | Decision for this repository |
| --- | --- | --- |
| NBA.com statistics | [NBA Terms of Use](https://www.nba.com/termsofuse), section 9, limits statistics to news/private non-commercial purposes, prohibits use connected with gambling, and restricts comprehensive regularly updated databases without consent. | **No NBA.com fetch integration.** `NbaGameLogAdapter` is payload-only for synthetic fixtures or data covered by a separate authorization. |
| nflverse core play-by-play and player stats | [nflverse licensing](https://github.com/nflverse#licensing) describes most datasets as CC-BY 4.0 and requires attribution. [The play-by-play license](https://github.com/nflverse/nflverse-pbp/blob/master/LICENSE.md) is CC-BY 4.0. Some separately identified FTN fields use CC-BY-SA 4.0 and are outside this adapter's foundation. | Eligible for a later offline fetcher with attribution and per-release license checks. This change only parses supplied player-stat and play-by-play payloads. |
| MLB Baseball Savant / Statcast | [MLB Terms of Use](https://www.mlb.com/official-information/terms-of-use) prohibit automated scripts that collect information from or interact with MLB digital properties. | **No Baseball Savant or MLB fetch integration.** `MlbStatcastAdapter` is payload-only for synthetic fixtures or data covered by a separate authorization. |

The adapter source names describe the expected schema; they do not grant data
rights. Production or commercial use requires an independent source/license
review and, where applicable, provider credentials and written permission.

## Availability and point-in-time rules

Every payload requires a `SourceSnapshot` manifest with all of the following:

- provider, dataset, immutable version, source URI, terms URI, and SHA-256;
- `observed_at`, the timestamp at which the collector actually received it;
- `available_at`, supported by one of the explicit evidence bases below; and
- an `is_fixture` flag that cannot disagree with the `fixture://` source URI.

`available_at` is never derived from a game date, game start, final score, file
name, or the time a current historical export claims to describe. Valid bases:

- `provider_published_at`: a timestamp published by the provider, such as a
  release's `published_at` field;
- `first_observed_at`: the collector's first receipt time, which must exactly
  equal `observed_at`; or
- `fixture_declared`: synthetic test metadata, always paired with
  `is_fixture=True`.

Manifest and observation validation compares times as UTC instants. Outcome
availability must fall between game start and receipt time, inclusive, even
when the local clock repeats an hour.

Downloading old results today does not make them historically available in a
backtest. Without an archived provider publication timestamp or a timestamped
collection record, their earliest trustworthy availability is today.

`SnapshotLedger` is an in-memory reference port for the future persistence
layer. It provides immutable, increasing snapshot versions, idempotent exact
retries, conflicting-version rejection, and strict `available_at < as_of`
selection. A durable implementation should preserve these semantics in a new
append-only store rather than update historical rows in place.
The ledger compares provenance and version timestamps as UTC instants.
Equivalent timestamp representations count as an exact retry when every
other field matches.

## Normalization and deduplication

- IDs are provider-namespaced (`sport:provider:game|player:provider_id`) so
  values remain stable without pretending different providers share an ID.
- Source-record IDs, source and terms URIs, snapshot IDs/versions, content
  digests, availability evidence, and fixture status travel with each row.
- Exact repeated source records are idempotent. The same provider record key
  with different content is rejected rather than silently choosing one.
- NBA rows with zero minutes produce no statistics. Only explicit
  `played=false` records can retract prior player-game statistics. Both
  NBA and nflverse mapped rows require a boolean when `played` is present.
- nflverse play rows are deduplicated by `(game_id, play_id)` before game/player
  aggregation.
- Statcast rows are deduplicated by
  `(game_pk, at_bat_number, pitch_number)` and only terminal `events` rows are
  used for plate-appearance outcomes.

These adapters intentionally cover a small set of directly additive prop
statistics. They do not infer complex scoring such as earned runs, settlement
rules, or absent fields.

The nflverse player-stat field names follow its
[published data dictionary](https://nflreadr.nflverse.com/reference/dictionary_player_stats.html).
The caller must enrich player-stat and play-by-play rows with an aware
`game_start` from a separately versioned schedule snapshot; a date-only field is
not silently converted to midnight. The same rule applies to Statcast event
rows, whose public export does not establish a trustworthy first-availability
timestamp.

## Fixtures and safe use

Everything under `tests/fixtures/historical_ingestion/` is invented test data,
not copied provider data, a live forecast, or evidence of profitability. The
ledger excludes fixtures from point-in-time queries unless a test explicitly
sets `include_fixtures=True`.

The resulting observations may be passed to the uncalibrated empirical research
baseline. They must not be automatically routed to the market-edge API, live
trading, production deployment, or decisions that present the probabilities as
calibrated.

Run:

```text
python -m pytest tests/test_historical_ingestion.py
python -m pytest
```

## Player market coverage before import

Add `--validate-only --by-market` to `import-nba-game-logs`,
`import-mlb-game-totals` or `import-nflverse-weekly`. The report uses only
the current normalized batch. It never opens the archive or fills gaps from
other versions. Remove both flags to import.

`by_market` lists every supported market for the sport, including those with
no observations. Each entry counts distinct `games` and `player_games` with
that statistic. A recorded zero counts as an observation. A blank field
contributes none. An inactivity-only batch has zero observations throughout.

For statistics with an `opportunity_market`, the report matches the
denominator on both player and game. For example, receiving yards require
the same receiver's targets in that game. The counts `missing_opportunities`,
`zero_opportunities` and `positive_opportunities` sum to `player_games`.
Negative opportunity counts fail this check. Markets such as targets have
a null `opportunity_market` and omit the three counts.

These counts describe supplied records. They cannot establish roster
completeness, availability at a pregame cutoff or forecast accuracy.

## Offline NBA final game logs

Use a game-log payload you are authorized to retain. Save a private JSON
file with a `manifest` object using provider `nba_stats` and dataset
`player_game_logs`, and a `rows` array. Each row needs the stable
`GAME_ID`, `PLAYER_ID`, timezone-aware `GAME_START`, numeric minutes in
`MIN`, and an explicit `is_final: true` from independently verified final
game status. Include the available NBA game-log statistics by their usual
field names, such as `PTS`, `REB`, and `AST`.

Record the source and timestamp evidence in the manifest. Its
`content_sha256` must match `sha256_rows(rows)` from
`app.historical_ingestion`. The import rejects conflicting game starts and
requires the final snapshot's availability to follow every game start.

Include the optional JSON boolean `played` only when supported by verified
participation evidence. With `played=true`, supply positive minutes, using
fractional minutes for short appearances. With `played=false`, supply zero
minutes and omit other statistics or use nulls or zeroes. Conflicting
evidence fails validation. An omitted player or an unflagged zero-minute
row leaves previous observations untouched.

The CLI calls `NbaGameLogAdapter().ingest(manifest, rows)`. For programmatic
archive writes, append the returned manifest and observations together.
`normalize_final` returns only statistics. At cutoffs strictly after an
explicit inactivity correction becomes available, replay removes that
player's earlier markets for the game. A subsequent active revision restores
only supplied statistics. To recover corrections missed by an older import,
rebuild a separate archive from verified original versions in order.

```sh
python -m app.player_capture --db ~/.betlounge-private/player_stats.sqlite3 \
  import-nba-game-logs --file ~/.betlounge-private/nba-game-logs.json --validate-only
```

Omit `--validate-only` to append the validated records. Exact retries are
idempotent. By default each import needs at least one observation. For a
file containing only explicit nonparticipants, see [inactivity-only
corrections](#inactivity-only-corrections). Add `--fixtures`
only for an explicitly marked fixture manifest. The CLI works with local
files and makes no provider requests.

## MLB final game totals

`MlbGameTotalsAdapter` accepts a caller-mapped box-score snapshot with
dataset `mlb_player_game_totals` and the actual authorized source as
provider. Use one row per game and player. Supply stable `game_id` and
`player_id`, a timezone-aware ISO-8601 `game_start`, `is_final: true`,
and an explicit boolean `played`. Supply the corresponding source and
terms references, availability evidence, and `sha256_rows` digest on
the snapshot manifest for the mapped payload.

Pass game totals by normalized statistic name. Supported batting fields
are `plate_appearances`, `hits`, `total_bases`, `home_runs`,
`batter_strikeouts` and `walks`. Pitching fields are `batters_faced`,
`pitcher_strikeouts` and `hits_allowed`. Missing fields stay absent.
Explicit zero fields remain zero, and nonparticipants are excluded. This
allows the existing feature and label builders to pair opportunities and
outcomes within one source stream.

For versioned imports, the CLI uses `batch = MlbGameTotalsAdapter().ingest(manifest, rows)`
and stores `batch.manifest` with `batch.observations`. The statistics-only
`normalize` method omits correction evidence. All rows, including inactive
players, require a consistent start per game strictly before availability.
The CLI requires at least one statistic unless `--inactivity-only` is set.

An explicit `played=false` retracts prior batting and pitching totals for
that provider, game and player at cutoffs strictly after the revision became
available. Omitted players retain their history. A later active row restores
only supplied totals. Use distinct game IDs for each half of a doubleheader.
For older imports with missed corrections, rebuild a separate archive from
verified source versions in order. Existing immutable versions cannot be
overwritten with new evidence.

Use a verified final box score for official attribution, especially when
the batter or pitcher changes mid-appearance. The adapter makes no source
requests and derives no denominators from Statcast pitch rows.

Save authorized, mapped box scores privately as a JSON object with a
`manifest` object containing the fields above and a `rows` array of player
game totals. Set `content_sha256` to `sha256_rows(rows)` from
`app.historical_ingestion`. Use the earliest evidenced availability for the
whole snapshot, after the start of every game with player totals. If the
provider does not supply a trustworthy publication time, use the actual
first observation time for both `available_at` and `observed_at`.

```sh
python -m app.player_capture --db ~/.betlounge-private/player_stats.sqlite3 \
  import-mlb-game-totals --file ~/.betlounge-private/mlb-game-totals.json --validate-only
```

Validation checks the manifest, row digest and totals without opening the
archive. Run the same command without `--validate-only` to append the
snapshot. An exact retry reports `inserted: false`. The store checks version
and availability ordering at import. The command reports the number of games
with stored observations, the observation count, availability and the digest.
Add `--fixtures` only for a manifest explicitly marked as a fixture.

## Inactivity-only corrections

For a verified final NBA or MLB correction containing only nonparticipants,
use `--inactivity-only` on `import-nba-game-logs` or `import-mlb-game-totals`.
This allows a correction without a teammate's statistics. Supply the original
player and game IDs, the game start and a new version with the correction's
own availability evidence. Every row must explicitly set `played` to JSON
`false`. Supply zero NBA minutes. Other supported statistics must be absent,
null or zero. Empty files and mixed participation fail in this mode.

Use `--validate-only` to check the file without opening the archive. Omit it
to append the correction. The report counts unique supplied player-game IDs
in `inactive_player_games`, even if no prior record exists. Both `games` and
`observations` are zero because the file contributes no statistics. Earlier
totals remain visible at the exact availability cutoff. Only later views
apply the retraction, leaving unrelated player-games untouched.

## Timestamped nflverse weekly release assets

Use `app.nflverse_release.normalize_nflverse_weekly_release` with the original
CSV bytes and the GitHub API response for the public
[nflverse `stats_player` release](https://api.github.com/repos/nflverse/nflverse-data/releases/tags/stats_player).
Select the ID of the exact `stats_player_week_YYYY.csv` asset. Keep the verified
release metadata and file together privately. Also supply:

- `game_starts`, the required games by nflverse game ID with their independently
  verified timezone-aware kickoff times.
- `observed_at`, when the asset and its metadata were actually retrieved.
- `version`, the next immutable version for this stream in the private ledger.

The importer checks the asset's recorded size and SHA-256 against the CSV.
It uses the later of the public release time and the asset's update time
for the exact version's earliest admissible availability. The original
digest stays on the result and the existing snapshot manifest stores the
digest of the mapped rows. Rows without a player ID are counted and
excluded. Every requested game needs at least one identified player who
is not explicitly inactive.

If a weekly CSV includes a `played` column, the importer accepts `true`,
`false`, `1` or `0` after trimming whitespace and ignoring case. Blank or
unknown flags on identified players in requested games fail the import.
The mapped digest and duplicate checks include the boolean flag even for
inactive players. Only participants contribute observations when the flag
is supplied. Without this column, the existing mapping is unchanged.
Zero targets or yards alone cannot establish nonparticipation.

For participating rows, supplied `attempts`, `carries` and `targets` must be
nonnegative whole numbers that the archive can store exactly. Both validation
modes and import reject the entire batch before opening the archive if a
count is invalid. For example, `2.0` is valid and `1.5` is invalid. Empty CSV
fields remain missing, explicit zeroes are recorded and yardage can be
negative. This check does not revalidate previously stored snapshots.

An explicit `played=false` in a new weekly import retracts every earlier
market for that player and game only for cutoffs strictly after the
release's `available_at`. Earlier views and stored versions stay intact.
Omitting a player leaves previous observations in place. After a retraction,
a later active row restores only the stats it supplies.

Older archives lack the inactive record IDs needed for replay. If earlier
imports contained inactivity corrections, rebuild a separate archive from
the verified original assets in version order before evaluation. Reusing
an immutable version with different evidence will fail.

Import the result with
`store.append(batch.manifest, batch.observations)`. Attribute the data
to nflverse under its published CC BY 4.0 license.

A release tag can outlive multiple replacements of an asset. A current
CSV supplies no evidence of what its deleted predecessors contained or
when their values first appeared. Rerun coverage at the proposed split
dates before fitting anything. Keep intermediate asset versions if doing
ongoing research. The adapter makes no requests and does not establish the
availability of schedules, player decisions, or market quotes.

### Offline NFL release import

Save the exact GitHub release API response and its referenced weekly CSV
asset privately. Create a reviewed schedule JSON file with a nonempty
`source_uri`, timezone-aware `reviewed_at`, and a `games` array containing
`game_id` and timezone-aware `game_start`. Then run:

```sh
python -m app.player_capture --db ~/.betlounge-private/player_stats.sqlite3 \
  import-nflverse-weekly \
  --release-metadata ~/.betlounge-private/stats-player-release.json \
  --asset ~/.betlounge-private/stats_player_week_2026.csv \
  --asset-id GITHUB_ASSET_ID \
  --schedules ~/.betlounge-private/nfl-game-starts.json \
  --observed-at 2026-12-11T10:03:05Z --version 1 --validate-only
```

With `--validate-only`, the command checks the release, schedule, asset and
normalized batch in memory without opening or creating the archive. The
report replaces `inserted` with `validated` and adds two counts.

- `games_with_observations` counts requested games with at least one
  normalized statistic. Compare this with `games` (requested games).
  Explicit zeroes count. Blank fields do not.
- `inactive_player_games` counts distinct identified player-game records
  marked inactive in the selected games. Some may have no prior statistics
  in the archive.

Validation can succeed with incomplete stat coverage. To import the same
inputs, rerun without `--validate-only`. Only the actual write checks
version conflicts and availability ordering against existing snapshots.

Both modes run offline. They check the GitHub asset metadata, size and digest
and normalize only the explicitly listed games. Both report the asset and
schedule-file digests, availability time, observation count and number of
rows excluded for missing player IDs. They print no rows, credentials or
local paths. Import appends one immutable version to the private player
ledger. An exact retry reports `inserted: false`.

The schedule file's source and review time are operator evidence. Its digest
lets an evaluation record the exact file used, while the player ledger does
not independently prove that schedule source. Keep the source file alongside
the database. Use `--fixtures` only for synthetic tests.

### Offline player-outcome coverage audit

Before fitting a player-prop model, audit an explicit JSON array of the
original `PlayerDecision` records against a frozen label view:

```sh
python -m app.player_capture --db ~/.betlounge-private/player_stats.sqlite3 \
  audit-outcomes \
  --decisions ~/.betlounge-private/player-decisions.json \
  --labels-as-of 2026-12-11T10:03:05Z
```

The command reports aggregate decision, matched outcome, missing outcome,
identity/schedule conflict, missing opportunity and zero opportunity counts.
The label cutoff is strict: an observation first available at the cutoff is
not included. Outcomes or opportunity fields available at the original
pregame decision are quarantined as temporal conflicts rather than accepted
as labels. The command builds no features, fits no model, makes no network
requests and prints no player or game identifiers.

Add `--by-month` to group those counts by the UTC month of each
original pregame decision. Months with decisions and no matched outcomes
still appear. Each month applies the same frozen label cutoff.

Add `--earlier-labels-as-of` with an earlier timezone-aware timestamp to
compare the same decisions at two cutoffs in one archive replay. All selected
decisions must precede the earlier cutoff, and any decision window must end
by then. Both cutoffs exclude revisions available exactly at the cutoff.
The usual totals and archive fingerprint still refer to `--labels-as-of`.

The optional `label_changes` counts partition the decisions overall and
within each requested UTC decision month. Identity or timing conflicts at
either cutoff go to `conflict_at_either_cutoff`. Remaining decisions fall
into `missing_both`, `missing_to_matched`, `matched_to_missing`, `changed_value`
or `unchanged_value`. Value comparisons use only the target statistic.
An opportunity change alone leaves that value unchanged. The comparison
measures net changes between views. It cannot identify every intermediate
revision or establish why an outcome disappeared.

With both cutoffs, add `--opportunity-changes` to compare the denominator for
each outcome matched at both cutoffs. For example, a minutes correction can
change points per minute even when the point total stays the same. This
option works with or without `--line-transitions` and needs no lines on its own.

`opportunity_changes` counts transitions between `missing`, `zero` and
`positive` (for example, `missing_to_zero`). When both values are positive,
the report distinguishes `positive_increased`, `positive_decreased` and
`positive_unchanged`. Markets with no denominator, such as passing attempts,
count as `not_required`. Counts sum to `changed_value` plus `unchanged_value`
overall and in each requested UTC decision month. These are net changes
between archive views. They do not change pregame features or eligibility.

With both cutoffs, add `--line-transitions` to classify each matched pair
against the same predeclared numeric `line`. Supply a finite line on every
decision, including those outside the selected window. The report includes
the full decision file's `decisions_sha256`. Use `--expected-decisions-sha256`
with a digest recorded before evaluation to reject changes to those inputs.
A digest computed during the audit cannot establish when the lines were known.

`line_transitions` counts all nine combinations of `over`, `equal` and
`under` from earlier to later, overall and by UTC decision month when
requested. For example, `over_to_equal` counts outcomes revised from above
the line to exactly the line. The nine counts sum to `changed_value` plus
`unchanged_value` in `label_changes`. Missing or conflicting outcomes at
either cutoff are excluded. These comparisons describe revisions only.
They do not establish settlement, price availability or returns.

Use `--decision-start` and `--decision-end` with the full decision list
to audit a holdout. The start is inclusive, the end is exclusive, and the
end must be at or before the label cutoff. Windows that split a game's
decisions are rejected. The report records the UTC bounds and the number
of decisions outside the window.

The same file with per-decision lines can be used for quote, readiness and
outcome audits. To verify it, record the digest from
`player_prop_capture fingerprint-decisions --decision-lines` or
`assemble-decisions` and pass it to `audit-outcomes --expected-decisions-sha256`.
Verification requires a line on every record, checks the full file before
selecting the holdout or opening the archive, and includes the verified
`decisions_sha256` in the report. Outcome matching uses player, game and
statistic, independent of the listed line.

Add `--fingerprint-archive` to report `archive_sha256`. This digest covers
every stored version for the decision file's provider, dataset and fixture
mode that was available strictly before `--labels-as-of`. It remains scoped
to that stream even for an empty holdout window. Record the cutoff and pass
the saved digest as `--expected-archive-sha256` on a rerun to reject archive
changes that could affect coverage. The digest and outcome counts are
computed from the same read transaction. The digest records the stored
inputs and depends on the accuracy of their reported availability.

The audit opens an existing archive read-only. It also supports older
player-stat archives created before quote storage. A missing or invalid
database path stops the audit without creating or migrating a database.

Run this alongside the separate quote-coverage audit. A decision needs both a
verified outcome and a valid point-in-time price before it can enter a market
backtest. Missing values remain explicit and are never imputed.
