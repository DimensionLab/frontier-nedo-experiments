# SPDX-License-Identifier: Apache-2.0
import math

from frontier_nedo.motion import cycle

from frontier_nedo_harness.scenarios import open_hold_close


def test_the_door_waits_opens_holds_and_closes():
    p = open_hold_close(2.0, 0.5, 3.0)
    assert p(0.0) == 0.0 and p(0.5) == 0.0
    assert math.isclose(p(1.5), 1.0)  # open after half a period
    assert p(3.0) == 1.0 and p(4.5) == 1.0  # held open
    assert math.isclose(p(5.0), 0.5, abs_tol=1e-9)  # closing
    assert math.isclose(p(5.5), 0.0, abs_tol=1e-12) and p(9.0) == 0.0
    # without a delay or hold it is the single cycle it replaces
    q, c = open_hold_close(2.0, 0.0, 0.0), cycle(2.0)
    assert all(math.isclose(q(t / 10), c(t / 10), abs_tol=1e-12) for t in range(30))
