# SPDX-License-Identifier: Apache-2.0
"""Trained learned solvers shipped with the extension.

``guidewire_solver()`` is the default NeDO model for ``surgical/guidewire_insertion``: a
pooled NeDO network (width 89) trained on the energy alone, fine-tuned on full 90-step
insertions and then on insertions of up to 600 steps at 5-50 mm/s
(``configs/surgical-guidewire-long.yaml``). ``shipped_card()`` gives its lineage and
held-out results.

It is deployed with adaptive learned iterations on a float64 state: at least
``GUIDEWIRE_ITERATIONS`` updates, then more until the step passes force-balance acceptance
(``frontier.solvers.Acceptance``, ratio 0.05), at most ``GUIDEWIRE_MAX_ITERATIONS``:

    from frontier.solvers import build_problem, solve
    from frontier_nedo_surgical.learned import (
        GUIDEWIRE_ITERATIONS, GUIDEWIRE_MAX_ITERATIONS, guidewire_solver,
    )

    problem = build_problem("surgical/guidewire_insertion", {"speed": 0.006, "steps": 600})
    state, report = solve(guidewire_solver(), problem, problem.initial(),
                          iterations=GUIDEWIRE_ITERATIONS,
                          max_iterations=GUIDEWIRE_MAX_ITERATIONS, precise=True)
"""

from __future__ import annotations

from importlib.resources import as_file, files
from typing import Any

import torch
from frontier_nedo import NeDO

GUIDEWIRE_MODEL = "models/guidewire.pt"
# the iteration budget the model was fine-tuned for, with the memory carried after it
GUIDEWIRE_ITERATIONS = 20
# the cap of the adaptive learned iterations: the first step (empty solver memory) needs up
# to 180 and the step where a 20 mm/s push stops 226; others a median of 20 to 70
GUIDEWIRE_MAX_ITERATIONS = 300
# vessel centreline segments searched per contact vertex within a step (``contact_window``
# problem parameter): the 32 around its nearest one where the step starts. Over 5-50 mm/s the
# steps equal those of the full search (tests/test_fast_step.py); off (0) in training, where
# early iterates can move far
GUIDEWIRE_CONTACT_WINDOW = 32

_NEDO_PARAMS = ("width", "depth", "history", "initial_scale", "pool", "cells")


def nedo_from_checkpoint(data: dict[str, Any]) -> NeDO:
    """NeDO from a checkpoint dict: ``model`` (state dict) and ``card.model_params``."""
    card = data.get("card") or {}
    params = dict(data.get("config") or card.get("model_params") or {})
    solver = NeDO(**{k: v for k, v in params.items() if k in _NEDO_PARAMS})
    solver.load_state_dict(data.get("state_dict") or data.get("model") or data)
    return solver.eval()


def shipped_card(name: str = GUIDEWIRE_MODEL) -> dict[str, Any]:
    """The card stored with a shipped model: architecture, scenario, budget, training."""
    with as_file(files(__package__) / name) as path:
        return dict(torch.load(path, map_location="cpu", weights_only=True)["card"])


def guidewire_solver() -> NeDO:
    """The shipped guidewire model, in evaluation mode on the CPU."""
    with as_file(files(__package__) / GUIDEWIRE_MODEL) as path:
        data = torch.load(path, map_location="cpu", weights_only=True)
    return nedo_from_checkpoint(data)
