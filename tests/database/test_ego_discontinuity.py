"""Windows whose recorded ego pose teleports, and the keyframe holes that look like a jump in time.

The pose a writer stores is not always continuous: a source recording with holes in its ego
pose, resampled onto a uniform 10 Hz grid, bridges them without a record. A step-to-step
acceleration far above any vehicle's marks such a window.

``valid_mask`` cannot answer this. It marks "this keyframe had a kinematic_state message and a
LiDAR file", not "this pose follows from the one before it".
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from e2e_devkit.data.t4.constants import DEFAULT_MAX_EGO_ACCEL
from e2e_devkit.database.catalog.centers import accepted_centers, ego_discontinuities

DT = 0.1


def _cruise(n_frames: int, step: float = 1.0) -> np.ndarray:
    """A scene driven straight at a constant ``step`` metres per frame."""
    xy = np.zeros((n_frames, 4), dtype=np.float64)
    xy[:, 0] = np.arange(n_frames) * step
    xy[:, 2] = 1.0
    return xy


class TestTheCriterion:
    def test_constant_speed_is_never_condemned(self) -> None:
        assert not ego_discontinuities(_cruise(50)).any()

    def test_pulling_away_from_rest_is_not_a_discontinuity(self) -> None:
        """2 m/s^2 from a standstill: a ratio test flags it, this must not."""
        traj = np.zeros((50, 4), dtype=np.float64)
        t = np.arange(50) * DT
        traj[:, 0] = 0.5 * 2.0 * t**2
        traj[:, 2] = 1.0
        assert not ego_discontinuities(traj).any()

    def test_emergency_braking_survives(self) -> None:
        """8 m/s^2, about 1 g on dry asphalt, is a real manoeuvre."""
        speed = np.clip(10.0 - 8.0 * np.arange(50) * DT, 0.0, None)
        traj = np.zeros((50, 4), dtype=np.float64)
        traj[1:, 0] = np.cumsum(speed[:-1] * DT)
        traj[:, 2] = 1.0
        assert not ego_discontinuities(traj).any()

    def test_a_dropped_frame_is_condemned_at_walking_pace(self) -> None:
        """The reason the criterion is acceleration and not speed: a 1 m/s
        teleport never reaches any sane speed threshold, but it doubles a step
        that no vehicle can double in 0.1 s."""
        traj = _cruise(50, step=0.1)
        traj[25:, 0] += 0.5  # one frame missing: the step becomes 6x
        bad = ego_discontinuities(traj)
        assert bad is not None and bad.any()
        assert float(np.linalg.norm(traj[25, :2] - traj[24, :2])) / DT < 10.0

    def test_the_jump_condemns_both_transitions_it_spans(self) -> None:
        traj = _cruise(50)
        traj[30:, 0] += 5.0
        bad = ego_discontinuities(traj)
        assert bool(bad[29]) and bool(bad[30]), "the step in and the step out"

    def test_no_threshold_checks_nothing(self) -> None:
        traj = _cruise(50)
        traj[30:, 0] += 5.0
        assert ego_discontinuities(traj, max_accel=None) is None
        assert ego_discontinuities(traj, max_accel=0.0) is None

    def test_a_scene_too_short_to_difference_twice(self) -> None:
        assert ego_discontinuities(_cruise(2)) is None
        assert ego_discontinuities(None) is None


class TestTheGate:
    HISTORY, FUTURE = 31, 40

    def _centres(self, bad, dropped):
        return accepted_centers(
            range(self.HISTORY, 200 - self.FUTURE),
            history_frames=self.HISTORY,
            future_frames=self.FUTURE,
            bad_transitions=bad,
            dropped=dropped,
        )

    def test_a_clean_scene_keeps_every_centre(self) -> None:
        dropped: Counter[str] = Counter()
        kept = self._centres(ego_discontinuities(_cruise(200)), dropped)
        assert len(kept) == 200 - self.FUTURE - self.HISTORY
        assert dropped.get("rows_dropped_by_ego_discontinuity", 0) == 0

    def test_every_window_covering_the_jump_goes(self) -> None:
        """Including the ones that carry it in their HISTORY: the ego past is
        model input, so a teleport there is as wrong as one in the future."""
        traj = _cruise(200)
        traj[100:, 0] += 5.0
        dropped: Counter[str] = Counter()
        kept = self._centres(ego_discontinuities(traj), dropped)

        assert dropped["rows_dropped_by_ego_discontinuity"] > 0
        for centre in kept:
            window = traj[centre + 1 - self.HISTORY : centre + self.FUTURE + 1, :2]
            step = np.linalg.norm(np.diff(window, axis=0), axis=1)
            assert float(np.abs(np.diff(step)).max()) / DT**2 <= DEFAULT_MAX_EGO_ACCEL

    def test_the_gate_is_skipped_when_nothing_is_passed(self) -> None:
        traj = _cruise(200)
        traj[100:, 0] += 5.0
        dropped: Counter[str] = Counter()
        kept = self._centres(None, dropped)
        assert len(kept) == 200 - self.FUTURE - self.HISTORY
        assert dropped.get("rows_dropped_by_ego_discontinuity", 0) == 0


def test_the_gate_drops_the_centres_from_the_goal_on() -> None:
    dropped: dict = {}
    kept = accepted_centers(
        range(30, 80),
        history_frames=31,
        future_frames=40,
        post_goal=np.arange(120) >= 60,
        dropped=dropped,
    )
    # 30..59 are kept although their 40-frame future crosses the goal at 60.
    assert kept == list(range(30, 60))
    assert dropped == {"rows_dropped_by_post_goal": 20}


def test_the_gate_drops_exactly_the_marked_centres() -> None:
    waits = np.zeros(120, bool)
    waits[:53] = True
    dropped: dict = {}
    kept = accepted_centers(
        range(30, 80),
        history_frames=31,
        future_frames=40,
        route_start_waits=waits,
        dropped=dropped,
    )
    assert kept == list(range(53, 80))
    assert dropped == {"rows_dropped_by_route_start_wait": 23}


def test_a_slow_dropped_frame_is_caught_by_time_not_by_acceleration():
    # 1 m/s, one frame missing between index 4 and 5: the step doubles to 0.2 m,
    # which is 10 m/s^2 -- under the 30 m/s^2 acceleration threshold.
    times = np.array([0, 1, 2, 3, 4, 6, 7, 8], dtype=np.int64) * 100_000_000
    x = times * 1e-9 * 1.0
    trajectory = np.stack([x, np.zeros_like(x)], axis=1)
    assert not ego_discontinuities(trajectory).any()
    bad = ego_discontinuities(trajectory, frame_times_ns=times)
    assert bad.tolist() == [False, False, False, False, True, False, False]


def test_a_standstill_hole_is_caught_and_normal_jitter_is_not():
    times = np.array([0, 100_010, 199_990, 400_000, 500_000], dtype=np.int64) * 1000
    trajectory = np.zeros((5, 2))
    assert ego_discontinuities(trajectory, frame_times_ns=times).tolist() == [
        False,
        False,
        True,
        False,
    ]


def test_the_recordings_own_interval_sets_the_cadence_and_the_acceleration_scale():
    # A steady 5 m/s drive on a 0.2 s grid: no hole, and no acceleration (a 0.1 s default
    # would read every step as a hole).
    times = np.arange(8, dtype=np.int64) * 200_000_000
    trajectory = np.stack([times * 1e-9 * 5.0, np.zeros(8)], axis=1)
    assert not ego_discontinuities(
        trajectory, frame_interval_ns=200_000_000, frame_times_ns=times
    ).any()
    assert ego_discontinuities(trajectory, frame_times_ns=times).all()
