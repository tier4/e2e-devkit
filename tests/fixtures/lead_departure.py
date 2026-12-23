"""An ego that stands, then sets off, and the lead's set-off time, shared by the lead-departure tests."""

import numpy as np

from e2e_devkit.common.timestamps import s_to_ns
from tests.fixtures.margin import DT

ROWS = 120
LEAD_S = 3.0  # the lead sets off 3 s after the first row
LEAD_NS = s_to_ns(LEAD_S)


def setting_off(go_s, rows=ROWS, heading=0.0):
    """Poses `(rows, 3)` of an ego that stands until go_s, then speeds up at 1 m/s^2 along `heading`.

    It reaches 0.5 m/s 0.5 s after go_s.
    """
    t = np.arange(rows) * DT
    s = np.where(t > go_s, 0.5 * (t - go_s) ** 2, 0.0)
    return np.column_stack([s * np.cos(heading), s * np.sin(heading), np.full(rows, heading)])
