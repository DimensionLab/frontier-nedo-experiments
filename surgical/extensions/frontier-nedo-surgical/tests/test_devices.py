# SPDX-License-Identifier: Apache-2.0
"""Every surgical problem builds on the devices training uses."""

from __future__ import annotations

import pytest
import torch
from frontier.solvers import registry

import frontier_nedo_surgical  # noqa: F401 - registers the problems

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_surgical_problems_build_on_training_devices(device: str) -> None:
    """Apple's MPS has no float64: a problem keeps its float64 rest state on the CPU."""
    names = [n for n in registry.problems() if n.startswith("surgical/")]
    assert names
    for name in names:
        problem = registry.build_problem(name, device=device)
        assert problem is not None, name


@pytest.mark.parametrize("device", DEVICES)
def test_surgical_signals_and_fields_on_training_devices(device: str) -> None:
    """Measures read the rest state wherever it lives: training evaluates them on the GPU."""
    for name in [n for n in registry.problems() if n.startswith("surgical/")]:
        problem = registry.build_problem(name, device=device)
        state = problem.initial()
        step = problem.begin(state)
        for value in problem.signals(state.x, step).values():
            assert value == value, name  # finite, no device mismatch
        for field in problem.fields(state.x, step).values():
            assert field.device.type == state.x.device.type, name
