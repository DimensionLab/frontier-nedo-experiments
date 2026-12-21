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
