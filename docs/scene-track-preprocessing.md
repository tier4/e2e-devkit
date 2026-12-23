# Joining broken Scene tracks

Join a tracker's broken IDs in the data layer before passing a Scene to any
evaluator. No Source runs this preprocessing automatically. It requires a NumPy
Scene with annotations and known ego
XY positions, but no map, ego shape, or evaluation reference. Known annotation
and ego-pose timestamps must align with Scene rows. Unknown times keep their
row association; preprocessing never rewrites measurement times.

```python
from e2e_devkit.evaluation.contacts.track_pieces import (
    find_track_aliases,
    merge_scene_tracks,
)

aliases = find_track_aliases(recorded_scene, ignored_track_ids=("known-bad-id",))
recorded_scene = merge_scene_tracks(recorded_scene, aliases)
executed_scene = merge_scene_tracks(executed_scene, aliases)
# Build target and ignored IDs against these public tracks, then give the same
# executed_scene to yielding, margin, and proposal-score evaluators.
```

Find aliases once on recorded evidence and reuse them for its executed versions.
Do not infer a different identity map from each model's executed path, or reuse
one recording's IDs in another recording. Neither function mutates its input.
Run this before building model-specific
`model_data`; applying aliases refuses a nonempty payload because its cached
track IDs and tensors cannot be updated generically.

`StitchRules` names every limit. A piece may continue another within `gap_s`
(0.5 s), with the same public category, similar median width and length, and a
position near the earlier piece's fitted continuation. Vehicles must also agree
in heading. `PositionTolerance` describes position noise and motion uncertainty.
The velocity fit is shared with collision evaluation in `sim.kinematics`.

At both ends the best candidate must beat the runner-up by `unique` (1.2), with
`unique_floor` (0.1) for near-perfect scores. Ambiguous pieces stay separate;
`unique=1` disables that guard. A merged chain is reconsidered for up to `passes`
(4) passes, and keeps its earliest piece's ID. Times are converted to whole rows
with `round`; nonzero limits that round to zero rows are refused.

Only boxes and cylinders with nonempty IDs, known XY, heading, category and
positive size participate in automatic matching. Cylinders with one positive finite
horizontal dimension use that measurement as both extents for matching.
Polygons, unknown IDs, unavailable values,
other categories and ignored IDs are preserved. A piece's full public lifetime,
including masked-geometry and polygon rows, prevents overlapping IDs from being
matched. The result retains observation
times, masks, geometry groups, velocities and categories. It adds no observations
in a gap. If supplied aliases would put two observations of one owner on the
same row, including observations in different geometry groups, preprocessing
raises `ValueError`. It never selects one observation and drops another.

`find_kept_track_joins(scene, kept_track_ids)` closes longer gaps (`JoinRules`,
3 s by default) only for the road users a caller keeps, on a recording whose
short-gap aliases are applied: the yielding targets picked by
`yield_crossing.targets.pick_targets`. A kept road user keeps its ID and never
joins another. Apply those joins after the short-gap aliases, found with the
same `StitchRules`, to the recording and to every execution;
`closed_loop.yielding.RecordedYieldEpisode` does all of this
([yield Scene evaluation](yield-scene-evaluation.md)). The ambiguity guard
must be checked on the chosen tracker and dataset.

Proposal scoring (PDMS/EPDMS) tracks a box by its public track ID, as NavSim
tracks by the dataset's tokens, and associates geometrically only the boxes
without an ID. Joining changes identities for consumers that read those IDs,
such as the yielding evaluator and the scorer. Targets use the canonical IDs
in the preprocessed Scene.
