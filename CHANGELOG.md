# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- `evaluate-scene-open-loop` exits with code 1 when a case failed, as `evaluate` and
  `evaluate-closed-loop` do, and logs which evaluators lost cases. It used to exit 0 without a
  message. The report is written as before, and has a new `evaluator_counts`: how many cases each
  evaluator scored, failed on or had no Scene or plan for. An evaluator that fails on every case is
  no longer just absent from the report.
- With `--launch-ranks`, ranks on one GPU (a GPU listed several times in `CUDA_VISIBLE_DEVICES`) share
  their CPUs, instead of each keeping to its own part of them. `usable_cpus()` in a rank, and with it
  the thread count of the `autoware_control` controllers, is still the rank's equal share. Such a
  rank also starts with `OMP_NUM_THREADS` set to that share, unless you set it yourself; every OpenMP
  and BLAS library in it follows it.
- `t4e2e database catalog refresh` refuses a devkit checkout with uncommitted changes, as
  `catalog build` does. `T4E2E_ALLOW_DIRTY=1` overrides it.
- `evaluate-closed-loop` gives a driver that implements `BindsMapResources` the dataset's stored
  Lanelet2 OSM, as `evaluate-scene-open-loop` already did.
- `pure_pursuit` with `longitudinal: autoware` now adds half the planned acceleration, as Autoware's
  longitudinal controller does with the node's trajectory. It used to command about half the
  acceleration and braking, so launches lagged and stops were weak: results from earlier versions
  are not comparable. It has the Autoware packages' default parameters: use `autoware_control` to
  simulate a specific vehicle.
- `object_avoidance` no longer passes a case in which no neighbour was observed during the judged
  time (`status_code` 2): the case has no verdict and its `success_rate_percent` is null, so success
  rates and pass counts can differ from those of earlier versions.
- Mining's `border_margin_m` defaults to 0 m instead of 0.1 m: a route's road-border offence, and with
  it the pseudo MpD, starts when the ego touches the border, and a repaired label is refused as
  `label_near_border` only when it touches or crosses one. A distance of exactly `border_margin_m`
  now counts as within the margin.
- Mining's `driven_m`, and with it the km of the pseudo MpD, leaves out the distance the simulator
  moves an ego on after a standstill, as `progress_m` does.
- `t4e2e database catalog build` and `refresh` refuse a dataset root that is missing or holds no scene.
  They used to publish an empty catalog in place of the current one.
- A second open-loop run with `recording` into the same output directory is refused with the advice to
  choose a fresh one, no longer with a bare `File exists`. A run that failed before it recorded a
  case does not block its directory any more.
- The package has a `py.typed` marker, so a type checker reads the devkit's annotations when it checks
  your code. mypy used to treat every imported name as `Any`, so it may now report errors it missed.
- In closed loop, an ego that starts within `goal_reach_m` of its goal, such as one that waits at a
  light for the whole row, now ends there only once the last recorded frame is served, in the
  `reproducer` mode as in the `replayer` mode. Such a row used to end as `goal`, and pass, before its
  first tick. Its results are not comparable with earlier versions; other rows are unchanged.
- A single-process `evaluate-closed-loop` run that cannot write its report, for example because the disk
  is full, keeps the rank's files. `merge_ranks` can then merge them again without a new rollout.
- `VideoWriter` puts a video at its path only once it is complete: leaving its `with` block on an
  error discards the video and keeps any file already at the path. `t4e2e visualize` uses it this
  way, so a run that fails or is interrupted no longer leaves a shorter video at `--output`, or
  damages an earlier one.
- Bird's-eye pictures and videos blend translucent shapes with what is under them: lane lines, lit
  lanes and stop lines now show through the vehicles on them.
- Higher minimum versions: shapely 2.1, DuckDB 1.2, torch 2.2, numpy 1.26, scipy 1.11.2, PyYAML 6.0.1
  and zstandard 0.22. The devkit did not work, or could not be installed, with the older versions it
  allowed. The `training` extra needs pytorch-lightning 2.6.6, which fixes GHSA-qqmf-gpg7-g8gw.
- The constant-velocity baseline fails on a Scene whose ego velocity at the anchor is unknown. It
  used to plan a standstill there.
- A key given twice in a YAML or JSON config is now an error that names it, instead of the last
  value silently winning. An evaluation's `run.json` is read as JSON only.
- The closed-loop evaluation's event and strong-brake windows are times (0.3 s and 0.5 s) instead of
  numbers of ticks, and the recorded acceleration is smoothed over 0.2 s to each side instead of two
  frames. Recordings at 10 Hz are judged as before; at other rates the counts of strong brakes, near
  misses, road-border hits and red-light violations, the harsh and gentle values of `gt_speed` and
  the traces' `gt_accel_mps2` and `gt_accel_diff_mps2` can change. With frames stored 33,333,333 ns
  apart (30 Hz), a turn-indicator interval counts from 9 frames instead of 10. In Python,
  `event_onsets`, `clearance_block`, `road_border_block`, `red_light_block`, `strong_brake_steps` and
  `strong_brake_block` need `dt`, the seconds between ticks, and `CLEAR_S` replaces `CLEAR_TICKS`.
- `evaluate-closed-loop` refuses a config whose pass check is not `true` or `false` (the text
  `"false"` counted as `true`), whose `simulator.episode_s` is not positive, whose
  `simulator.goal_reach_m` or `mining.moving_mps` is negative, or whose `perturbations` are not
  finite. It also refuses these numbers, and `mining.border_margin_m`, when they are written as text,
  which used to work. That includes `2e1` without quotes: YAML reads it as text, so write `20`.
- `t4e2e evaluate` shows the traceback of an error while scoring. It used to print such an error in one
  line, as if your input were wrong. A bad run, config or output directory is still one line.
- `t4e2e datalist --output` and `AnchorDataList.write` refuse to write a list over the dataset index it
  reads, as range and open-loop lists already did. An anchor list written to a symbolic link now goes
  to the file the link points to, instead of replacing the link.
- `t4e2e datalist` follows `-q` and `-v`: `-q` prints warnings and errors only, `-v` also debug lines.
  It used to print its INFO lines whatever you asked for. The build log beside the list still holds
  the INFO lines.
- `evaluate-closed-loop` writes a rank's rows, clearance digests, mining records and failures after
  every batch instead of after the last one. A run that stops early leaves the rows it judged in
  `segments_<rank>.jsonl`; it still has to run again to get a report.
- `t4e2e database catalog sql` and `--where` run one statement that reads, and run it once. `COPY`,
  `CREATE`, `INSTALL`, `EXPLAIN` and a second statement are refused: they used to run, and could write
  files. In Python, `Catalog.select` returns the column names and the rows; `Catalog.columns` is gone.
- The constant-velocity baseline plans in the axes of the ego at the anchor for every Scene. On a
  Scene in other axes (a stored window, or a source with `reanchor: false`) it used to drive along
  the Scene's axes: its results on such Scenes from earlier versions are wrong. A Scene whose ego
  heading at the anchor is unknown is now refused.
- `evaluate-closed-loop` refuses a `simulator.episode_s` that is longer than the recording left after
  a row of the anchor list. Such a row used to get a shorter episode without notice; its goal is
  nearer, so it passed more easily and raised the pass rate. Set `episode_s` to at most the
  `--future-seconds` of the list, or build the list with a longer one. The example config now has 8 s,
  the default future of a list, instead of 20 s.
- New LiDAR packs carry a checksum per frame, so reading a damaged one raises an error that names
  the file and frame instead of returning wrong points. Packs written before are read as before,
  without that check.
- Camera frames decoded from mp4 are read-only, as frames from JPEG directories already are. One
  array serves every window that reads a frame, so an edit in place used to change later reads; code
  that edits a frame has to copy it first.
- Counts and limits below what an option takes are refused on the command line: `--max-scenes`,
  `--limit-per-scene`, `--center-stride`, `--workers` and `--launch-ranks` below 1,
  `--center-pair-period` below 2, and a negative or non-finite `--keep`, `--older-than`, `--limit`,
  `--max-ego-accel` or audit limit. `datalist --max-scenes 0` used to build a list of one scene, and
  `database catalog prune` with a negative `--keep` or `--older-than` could remove versions that its
  defaults keep. `DataListBuildConfig` refuses the same counts.
- Stopping a `--launch-ranks` run now stops its ranks and their child processes: SIGTERM to the
  launching process used to leave them running and holding their GPUs, and SIGINT to it alone did
  nothing until they finished. `orchestration/run.json` names the signal in `stopped_by`. The ranks
  are no longer in the launching process's process group, so SIGKILL to that group no longer ends
  them. A script that stops a run this way has to send SIGTERM and wait for the command to end, which
  takes up to about 10 s.
- A batch that fails is freed from memory before its halves are tried, also with a `SessionDriver`.
  After a batch ran out of GPU memory, the smaller batches used to run out too, and every case of the
  batch was lost.
- When a `case_policy` raises for a sample, only that sample fails, as the documentation says and as
  with `span_policy`. It used to stop the whole open-loop run.
- A bad `RANK` or `WORLD_SIZE` in the environment now ends `t4e2e` with a one-line message, instead of
  a traceback. So does one of them without the other. `RANK` alone used to be ignored, so every
  process of a run split by hand did the whole job.
- `--launch-ranks` with `--device cpu` no longer needs as many visible GPUs as ranks, and
  `CUDA_VISIBLE_DEVICES=-1` now counts as no GPU.
- `evaluate-closed-loop` no longer refuses to merge a run whose data list has two rows on one LiDAR
  frame, which happens where a sweep is missing. The second row's route now ends `~r<start_row>`.
- Mining finds a route's first offence on any tick after the first. With `replan_steps` above 1 it
  skipped the ticks before the second plan, so a route that hit something there could be recorded as
  `clean` and count as offence-free in the pseudo MpD.
- `t4e2e visualize --rollout` fills its whole view with the map and the vehicles when the simulated ego
  is far from the recorded one. The far side of the view used to be empty.
- `viz.render` no longer has `DistanceLineLayer`, `FramePayload.distance_lines`, `EgoReadout.accel`,
  `style.DISTANCE_LINE` and `RenderOptions.axes`, which nothing in the devkit used. Unless you set it,
  the half width of `RenderOptions` is now the payload's.
- `AnchorDataList.write` refuses a list with no rows or a repeated row, instead of writing a file that
  cannot be loaded. Writing and loading an anchor list now also refuse a centre outside its
  recording, which used to load and then fail when the row was read. Loading refuses a scene table
  that names a scene twice, which could hide a repeated row.
- `t4e2e database catalog check` reads every column of every table and reports what cannot be read, a
  table that does not hold the rows the manifest records and a missing `dataset/index.json`. It used
  to crash on a table directory without files and on a file it could not open, and to pass the rest.
- The ego shift (`check_shifts`, `shifted_scenes`) refuses a move that is not finite.
  `shifted_scenes` used to return a Scene with NaN ego poses for one. Without any move,
  `shifted_scenes` now returns no Scenes instead of failing.
- `fingerprint` reads every value of an array, where two large arrays could share a fingerprint, and
  refuses a value whose text differs between processes, such as a set. The fingerprint of a value that
  holds NumPy arrays or scalars changes.
- `row_plans` accepts poses as a tensor on a GPU or with gradients, as `batch_plans` does.
- `T4SceneDistributedSampler` refuses `scene_groups()` that miss or repeat a row, and repeat
  counts that are not whole numbers of at least 1. It used to accept both and visit other rows,
  or other numbers of copies, than asked for.
- `evaluate-scene-open-loop` in a single process writes `report.json` itself and prints it, as
  `evaluate-closed-loop` does; it no longer needs `--launch-ranks 1` or a second call with
  `--action merge`. It used to print the rank's summary with every case ID. One rank of several, or a
  process whose launcher set `WORLD_SIZE`, prints nothing: its results are in
  `rank-<rank>/summary.json`.
- `TorchPlanner` takes its device as every other component does (`common.devices.resolve_device`):
  it accepts `auto`, and `auto` is its default, so a planner built without a device runs on this
  process's GPU when CUDA is available. The default used to be the CPU; pass `"cpu"` to keep it.
- `evaluate-closed-loop` writes `null`, not `Infinity`, in `segments.jsonl`, `summary.json` and the
  rollout traces for what was not measured, and a run with no finished rollout has `null` for its
  pass rate and means instead of 0 and `Infinity`. Code that reads these files must handle `null`.
- `training.plan_score.group_metrics` refuses a metric name that two evaluators report, and a
  value that is not finite. It used to keep only the last evaluator's value, and to pass NaN on. All
  behavior evaluators report `success_rate_percent`: pass them one at a time, as
  `group_metrics({name: group[name]})`.
- `object_avoidance` and `lane_change` now score on their `device`, the GPU when there is one, instead
  of always on the CPU. `object_avoidance`, `stop_overshoot`, `arrival` and `lane_change` score all
  Scenes of a batch in one call. This does not change scores. `lane_change` can be slower with
  `device: cpu`.
- A copy of a dataset (`cp -r`, a sync, a download) now has the same identity as the original: file
  modification times are no longer part of it. Identities that earlier versions recorded no longer
  match, so a recorded evaluation made before refuses its reference source, and results judged before
  refuse their execution datasets; record or judge them again.
- The identity of an anchor data list no longer depends on how its rows are split into runs: a list
  thinned at run time (`input.center_stride`) and the same list saved and loaded again now have one
  identity. The identity recorded for a list narrowed at run time can change, so finish a closed-loop
  run that uses `input.center_stride` or `input.max_rows` with one version of the devkit.
- Damaged sensor files are named: a LiDAR pack cut off to a few bytes is `not a T4 LiDAR pack`
  instead of an `OSError`, an mp4 camera whose `compression_manifest.json` cannot be read says why,
  and a camera directory that cannot be listed raises instead of reading as one without frames.
- The totals of `summary.json` have `pass_rate_of_all_routes`: the passes over every row of the run, a
  failed rollout counted as not passed. `pass_rate` counts the rolled-out rows only, so a planner that
  crashed on a hard row could score higher than one that did not.
- A case span half way between two steps, such as 3.15 s on a 10 Hz Scene, is judged over the same
  number of steps that the prediction has to cover (32, not 31).
- A `device` that names a GPU the process does not see, such as `cuda:7` on a machine with one, is
  refused at once, instead of failing at the first use of the GPU.
- The pooled `mean_gt_deviation_m` and `gt_deviation_unmeasured_rate` of `summary.json` weigh a
  diverged rollout by every tick it was measured at, one more than `n_steps_run`. It weighed too little
  before, so these two pooled values change for runs with diverged rollouts. So does the pooled
  `reproducer.repeat_step_rate`, which counted that tick as a repeat but not in the total.
- `margin` and `lane_goal` take the median of an even number of speeds or headings as the mean of
  the two middle values, not the lower one: a road user near `standing_mps` or
  `oncoming_heading_deg` can change its role.
- `lane_change` takes the half width of a lane as the median of its points, not the lower of the two
  middle values. It grows by up to a few centimetres where the width of the lane varies, so a lane
  change that ends right at the limit can get another verdict.
- `proposal_score` with `version: v2` projects time to collision only from the poses whose projection
  ends within the horizon, as NAVSIM v2 does. A plan can no longer fail for a road user it would reach
  after the horizon. It can also lose the exemption of the human penalty filter, when the recorded
  drive failed only for such a road user. The Scene needs 40 future rows instead of 49.
  `version: v1` is unchanged.
- `history_comfort` of `proposal_score` with `version: v2` filters accelerations over 8 steps and
  jerks over 15, as NAVSIM v2 does, instead of over the whole window. Short hard brakes that the long
  window hid now fail it. `version: v1` is unchanged.
- A mistake in what you give a command (a config or data list that is missing, empty or broken, an
  unknown key or option, a value of the wrong type, a driver or checkpoint that does not exist, a SQL
  error) ends it with one line on stderr and exit code 2 instead of a traceback. `-v` also prints the
  traceback. With `--launch-ranks`, a mistake that only a rank finds, such as a data list that does
  not exist, is in the logs of the ranks (`orchestration/rank-<rank>.log`), and the exit code is 1.
  An error inside your own driver or in the devkit still shows a traceback. In Python, these
  refusals are `DevkitError`, a `ValueError`: a missing data list or config no longer raises
  `FileNotFoundError`, and an unknown evaluator option no longer raises `TypeError`.
- `evaluate-closed-loop` checks the values of `executor.params` for `placed` and `pure_pursuit` before
  it builds the driver. A wrong one used to fail every route. Some that used to run are refused too:
  a negative time or speed, `true`, `.nan`, `.inf`, and a `half_window` below 1.
- The closed loop and the ego shift read road borders at their recorded height. They read them at
  height 0, which moved the borders sideways when a map is registered to its Scene with roll or
  pitch. Results change only for such Scenes, and they now need a map with observed elevation.
- A scene that `catalog build` fails to read leaves only its path and its error in the catalog. It
  used to keep what had been read before the error, such as its frames, in the other tables.
- Publishing a catalog or an audit backup no longer clears the umask for a moment, in which a file
  that another thread created could be writable by everyone. Publishing now needs Linux's `/proc`.
- `stop_line` and `lane_change` refuse `stopping_deceleration_mps2: 0` and
  `minimum_lateral_shift_m: 0` when the evaluator is built, instead of failing every case.
- `measure-latency` refuses a source without Scenes before it builds the driver. It failed with a
  `ZeroDivisionError`, or wrote a report without timings when `warmup` is 0.
- A large anchor data list loads almost 3 times faster: its runs are checked and expanded as one
  array instead of one at a time. Iterating over its rows no longer builds lists of every row before
  the first one.
- `proposal_score` is about twice as fast, on the CPU and on the GPU. On the GPU it needs more memory:
  750 MiB at its peak instead of 66 MiB, for 128 cases of the public recording.
- `--action merge` and `results.case_records` refuse the records of a `cases.jsonl` that another
  devkit wrote in another format version. The version was written and never read.
- A merge of open-loop ranks that ran with other settings names the ranks and the settings, for
  example `{'rank-1': ['batch_size']}`. It said only that "the ranks ran different runs".
- Drawn open-loop cases that share an `output_name` and an anchor time all keep their picture: the
  later ones get their source index in the file name. The second one used to stop the run, or the
  merge, without a report.
- `pure_pursuit` with `longitudinal: first_step` stands still behind a plan that stands still. It used to
  drive the few cm between the ego and the plan's first pose again on every replan, so a stopped ego
  crept on, and one just past the plan's stop sped up. A new plan slower than 0.2 m/s now moves the ego
  by at most the plan's following step, and a step backwards no longer drives it forwards. Rollouts with
  stops are not comparable with earlier versions. In the `reproducer` mode an ego that has stood for 100
  ticks is placed back on the recording, which fails the `snap` pass condition where it is enforced. And a
  stop loses its last, partial step, so its braking over 0.5 s reads up to a fifth stronger.
- `MapQueries.red_light_crossings` no longer takes `signal_caches`: it shares the signals of the
  segments of one call itself. Pass the segments of one plan in one call.
- `evaluate_stop_line`, `evaluate_stop_overshoot`, `route_chain` and `stop_line_positions` no longer
  take `zero_is_padding`, which was `True` by default: a point at the origin is a point, not padding.
  The evaluators always read it so.
- `T4NavSimScorer` refuses a plan with a NaN or infinite pose within the horizon. Such a plan got 1.0
  in most metrics.
- `resample_plan` and the evaluators read a plan only up to the end of their grid. A NaN in the next
  pose used to spoil the last pose of the grid, and the behavior evaluators refused such a plan.
- `--timing` counts the time of a stage that fails, such as a batch that is then split to find the
  bad row, instead of leaving it out.
- `t4e2e database catalog build` and `refresh` start no more worker processes than there are scenes,
  and `t4e2e datalist` one for every four. A single scene, or a list of up to four, no longer waits a
  few seconds for a worker to start.
- A recording ID, a dataset index's Scene path and manifest path, and a path given to the Scene
  writer are refused when they contain `..` behind a backslash or start with a backslash, as a data
  list's scene paths already were. `is_safe_scene_path` is removed from
  `e2e_devkit.data.t4.datalists`; use `e2e_devkit.data.t4.recording.is_dataset_relative`.
- Every metric of `proposal_score` judges the simulated drive that follows the plan, as in NAVSIM.
  Driving direction, lane keeping, traffic lights and ego progress judged the poses of the plan, so
  their scores change.
- `trajectory_hit` refuses a plan whose interval is not the Scene's, as `prediction_error` does. It
  used to score such a plan between its poses. A Driver returns plans on the Scene's interval.
- An open-loop run writes a drawn case to `cases.jsonl` once, when its drawing has finished, instead
  of before and again after it. A run stopped while drawing lacks the lines of the scoring group it was
  saving, as before, and of up to `batch_size` earlier cases that waited for their picture.
- `t4e2e visualize` names the time at which a short plan's displacement error is read, for example
  `FDE@2s` for a 2 s plan. It said `FDE@4s`.
- Merging the ranks of an open-loop run needs much less memory: it reads the cases' diagnostics one
  case at a time.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with metrics ported from NAVSIM v1 and v2
  ([differences](docs/scene-open-loop.md#differences-from-navsim)), displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
