"""route_progress: distance to the recorded path while the path runs alongside."""

import pytest
import torch

from e2e_devkit.evaluation.route_progress import (
    distance_to_path,
    path_progress,
    route_check,
)

PATH = torch.stack([torch.linspace(0.0, 50.0, 51), torch.zeros(51)], -1).double()  # 50 m east
LINES = {"deviation_m": 5.0, "end_margin_m": 5.0}


def column(x, y):
    return torch.stack([torch.as_tensor(x).double(), torch.as_tensor(y).double()], -1)


def test_an_ego_beside_the_path_stays_on_the_route():
    ego = column(torch.linspace(0.0, 40.0, 41), torch.full((41,), 1.0))
    assert route_check(ego, PATH, **LINES) == (None, pytest.approx(1.0))


def test_the_first_row_beyond_the_line_leaves_the_route():
    ego = column(
        torch.linspace(0.0, 40.0, 41), torch.cat([torch.zeros(20), torch.full((21,), 6.0)])
    )
    assert route_check(ego, PATH, **LINES) == (20, pytest.approx(6.0))


def test_the_deviation_is_exact_between_path_points():
    ego = column(torch.tensor([10.4, 20.25]), torch.tensor([0.3, -0.7]))
    sparse = PATH[::10]  # vertices 10 m apart
    assert route_check(ego, sparse, **LINES) == (None, pytest.approx(0.7))


def test_past_the_end_margin_the_path_no_longer_runs_alongside():
    ego = torch.tensor([[46.0, 0.0], [52.0, 8.0], [60.0, 20.0]], dtype=torch.float64)
    assert route_check(ego, PATH, **LINES) == (None, 0.0)


def test_a_path_without_length_is_refused():
    with pytest.raises(ValueError, match="positive length"):
        route_check(
            torch.zeros(3, 2, dtype=torch.float64), torch.zeros(4, 2, dtype=torch.float64), **LINES
        )
    with pytest.raises(ValueError, match="positive length"):
        distance_to_path(torch.zeros(3, 2, dtype=torch.float64), torch.zeros(4, 2).double())


def test_distance_to_path_runs_to_the_path_or_past_its_ends_to_the_end_points():
    ego = column(torch.tensor([20.0, 53.0, -3.0]), torch.tensor([-3.0, 4.0, 4.0]))
    # Before the start, to the first point within 1e-5 m (TorchPolyline's smallest arc length).
    assert distance_to_path(ego, PATH).tolist() == pytest.approx([3.0, 5.0, 5.0], abs=1e-4)


def test_path_progress_is_the_arc_length_of_the_nearest_point():
    path = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], dtype=torch.float64)
    ego = torch.tensor([[5.0, 1.0], [11.0, 5.0], [-3.0, 0.0], [10.0, 13.0]], dtype=torch.float64)
    # Beside the first leg, beside the second, before the start (0), past the end (the length).
    assert path_progress(ego, path).tolist() == pytest.approx([5.0, 15.0, 0.0, 20.0])
    with pytest.raises(ValueError, match="positive length"):
        path_progress(ego, torch.zeros(3, 2, dtype=torch.float64))
