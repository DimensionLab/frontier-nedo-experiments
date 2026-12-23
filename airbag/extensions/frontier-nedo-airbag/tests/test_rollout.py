# SPDX-License-Identifier: Apache-2.0
"""Whole-rollout comparison: distances per body and window, signals, stored rollouts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from frontier_nedo_airbag.rollout import (
    compare,
    distances,
    read,
    signal_errors,
    windows,
)

BODIES = {"cushion": (0, 4), "head": (4, 6)}


def _rollout(shift_mm: np.ndarray, head_mm: float = 0.0) -> dict:
    steps = len(shift_mm)
    frames = np.zeros((steps, 6, 3))
    frames[:, 1, 0] = 1e-3 * shift_mm  # one cushion vertex moves along x
    frames[:, 5, 2] = 1e-3 * head_mm
    t = np.arange(steps) * 1.25e-4
    return {
        "frames": frames,
        "times": t,
        "signals": {
            "pressure_kpa": np.linspace(0.0, 15.0, steps) + 0.1 * shift_mm,
            "volume_l": np.linspace(3.0, 40.0, steps),
            "head_accel_g": np.linspace(0.0, 4.0, steps),
            "head_force_n": np.zeros(steps),
        },
    }


def test_distances_are_the_largest_vertex_distance_per_body_in_mm():
    ref = _rollout(np.zeros(9))
    learned = _rollout(np.arange(9.0), head_mm=0.05)
    d = distances(learned["frames"], ref["frames"], BODIES)
    assert d["cushion"] == pytest.approx(np.arange(9.0))
    assert d["head"] == pytest.approx(np.full(9, 0.05))


def test_windows_split_at_ignition_and_at_the_reference_branch():
    error = np.arange(9.0)  # substep k is k mm away
    w = windows(error, ignition=4, split=7)
    assert set(w) == {
        "whole",
        "reproducible reference (substeps 1-6)",
        "before ignition (substeps 1-4)",
        "ignition to substep 6",
        "substeps 7-8",
    }
    assert w["reproducible reference (substeps 1-6)"]["max"] == 6.0
    assert w["before ignition (substeps 1-4)"]["max"] == 4.0
    assert w["ignition to substep 6"]["max"] == 6.0
    assert w["substeps 7-8"]["final"] == 8.0
    assert set(windows(error, ignition=4)) == {
        "whole",
        "before ignition (substeps 1-4)",
        "after ignition (substeps 5-8)",
    }
    assert set(windows(error)) == {"whole"}


def test_compare_reports_the_bound_the_bodies_and_the_signals():
    ref = _rollout(np.zeros(9))
    learned = _rollout(np.array([0, 0.5, 1.0, 1.5, 1.9, 2.5, 3.0, 3.5, 4.0]), head_mm=0.05)
    out = compare(learned, ref, bodies=BODIES, ignition=4)
    assert out["cushion_within_bound_until_substep"] == 4
    assert out["cushion_substeps_within_bound"] == pytest.approx(4 / 8)
    assert out["cushion_error_mm_per_substep"] == [0, 0.5, 1.0, 1.5, 1.9, 2.5, 3.0, 3.5, 4.0]
    assert out["error_max_mm_by_body"] == {"cushion": 4.0, "head": 0.05}
    assert out["other_bodies_error_mm"]["max"] == pytest.approx(0.05)
    assert out["start_difference_mm_by_body"] == {"cushion": 0.0, "head": 0.05}
    p = out["cushion_signals"]["pressure_kpa"]
    assert p["difference_max"] == pytest.approx(0.4)
    assert p["difference_max_relative"] == pytest.approx(0.4 / 15.0)
    assert out["cushion_signals"]["volume_l"]["difference_max"] == 0.0
    assert out["injury_relative_error"]["head_peak_g"] == pytest.approx(0.0)
    assert "torso_force_n" not in out["cushion_signals"]  # a signal neither rollout has


def test_signal_errors_skip_missing_signals():
    a = {"pressure_kpa": np.array([0.0, 1.0])}
    assert signal_errors(a, {"volume_l": np.array([1.0, 2.0])}) == {}


def test_a_cached_rollout_reads_back(tmp_path):
    ref = _rollout(np.zeros(5))
    path = tmp_path / "ref.pt"
    torch.save(
        {
            "frames": list(ref["frames"]),
            "times": ref["times"].tolist(),
            "signals": {k: v.tolist() for k, v in ref["signals"].items()},
            "bodies": BODIES,
        },
        path,
    )
    back = read(path)
    assert back["frames"].shape == (5, 6, 3) and back["frames"].dtype == np.float64
    assert back["bodies"] == BODIES
    assert back["signals"]["volume_l"] == pytest.approx(ref["signals"]["volume_l"])


def test_a_prediction_store_reads_back_its_solved_vertices(tmp_path):
    zarr = pytest.importorskip("zarr")
    store = tmp_path / "case.zarr"
    root = zarr.open(str(store), mode="w")
    points = np.random.default_rng(0).normal(size=(3, 9, 3)).astype(np.float32)
    root.create_array("points_t", data=points)
    root.create_array("times", data=np.arange(3) * 1.25e-4)
    root.create_group("signals").create_array(
        "pressure_kpa", data=np.arange(3, dtype=np.float32)[:, None]
    )
    root.attrs["learned_solver"] = {
        "bodies": [
            {"name": "cushion", "points": [0, 4]},
            {"name": "head", "points": [4, 6]},
            {"name": "seams", "points": [6, 9], "detail": True},
        ]
    }
    back = read(store)
    assert back["bodies"] == BODIES
    assert back["frames"].shape == (3, 6, 3)  # surface detail follows the solved vertices
    assert back["frames"] == pytest.approx(points[:, :6])
    assert back["signals"]["pressure_kpa"] == pytest.approx([0.0, 1.0, 2.0])
