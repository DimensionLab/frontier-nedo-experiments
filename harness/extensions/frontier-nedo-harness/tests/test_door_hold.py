# SPDX-License-Identifier: Apache-2.0
import json
import math
from pathlib import Path

import pytest
import torch
from frontier_nedo.motion import cycle

from frontier_nedo_harness.scenarios import PROBLEMS, open_hold_close

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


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


def test_routing_motions_wait_and_hold() -> None:
    from frontier_nedo_harness.routing import motion_profile

    p = motion_profile("cycle", 2.0, 0.5, 3.0)
    assert p(0.5) == 0.0 and p(3.0) == 1.0 and math.isclose(p(5.5), 0.0, abs_tol=1e-12)
    r = motion_profile("ramp", 1.0, 0.25)
    assert r(0.25) == 0.0 and math.isclose(r(1.25), 1.0)
    with pytest.raises(ValueError, match="hold"):
        motion_profile("sine", 1.0, 0.0, 1.0)


def test_door_problem_runs_the_held_schedule_and_draws_ranges() -> None:
    gen = torch.Generator().manual_seed(0)
    fixed = PROBLEMS["harness_door"](
        {"period": 2.5, "delay": 0.5, "hold": 4.5, "contact": "cubic"}, gen
    )
    assert fixed.steps == 900  # (0.5 + 2.5 + 4.5) s at 120 Hz
    assert fixed.meta["hold"] == 4.5 and fixed.meta["delay"] == 0.5
    drawn = PROBLEMS["harness_door"]({"delay": [0.0, 1.0], "hold": [2.0, 5.0]}, gen)
    assert 0.0 <= drawn.meta["delay"] <= 1.0 and 2.0 <= drawn.meta["hold"] <= 5.0


def test_door_routing_uses_the_cubic_barrier() -> None:
    from importlib.resources import files

    for text in (
        (EXAMPLES / "door_harness.json").read_text(),
        (files("frontier_nedo_harness") / "routings/door_harness.json").read_text(),
    ):
        contact = json.loads(text)["contact"]
        assert contact["kind"] == "cubic" and contact["gap_ratio"] == 1.0
