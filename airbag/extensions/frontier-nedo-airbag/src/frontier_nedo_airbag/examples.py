# SPDX-License-Identifier: Apache-2.0
"""The interactive example of the airbag extension (``frontier.examples`` entry point):
withdrawn, :func:`examples` returns none.

:data:`AIRBAG`, an occupant's soft head and thorax loading an inflated, venting driver
airbag, is wrong over its 40 ms. The tissue (shear modulus 8 kPa) is too soft for a 35 g
pulse: it flows around the stiff cores into spikes. The converged float64 solution does the
same, and the shipped solver stays within 0.09 mm of it for the first 23 ms, so the model is
at fault and not the solver. Runs now stop where the tissue passes its stretch limit
(``scenarios.TISSUE_STRETCH_LIMIT``). The spec stays here to reproduce the fault; it goes back
into the gallery with a tissue model that lasts the whole run.

It runs the shipped default (:mod:`frontier_nedo_airbag.learned`): the shipped model, four
substeps per time step, float64 state, learned updates until the residual falls to 1e-3 of
its start, then L-BFGS when it is still above 0.05. The step runs eagerly in PyTorch (no
export). A frame of the rollout is one 0.5 ms time step.

Estimated run times (``est_seconds_gpu``) are CPU measurements scaled by 0.5 for a GPU worker:
the wall time of the default level baked on an Apple M1 Max (4 threads, on a machine heavily
shared with other jobs), the other levels scaled by their unknowns (by their step count where
only the time step changes). Estimates, not GPU measurements.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from frontier.examples import ExampleSpec, Level, ModelRef, Param, Rollout
from frontier.examples.capture import Out
from frontier.solvers import State
from frontier.solvers.run import Report
from frontier_nedo.examples import looks, run_problem

from .learned import FALLBACK_RATIO, OCCUPANT, SUBSTEPS, TARGET, substep

AIRBAG_MODEL = ModelRef("frontier_nedo_airbag", "models/airbag.pt")


def _float64(state: State) -> State:
    return State(
        state.x.double(),
        None if state.v is None else state.v.double(),
        state.t,
        state.index,
        memory=state.memory,
        aux=None if state.aux is None else {k: a.double() for k, a in state.aux.items()},
    )


def _step(model: Any) -> Callable[[Any, State], tuple[State, Report]]:
    def step(problem: Any, state: State) -> tuple[State, Report]:
        nxt, row = substep(
            model, problem, state, target=TARGET["float64"], fallback_ratio=FALLBACK_RATIO
        )
        # the substep reports ratios, not norms: residual0 1 keeps Report.ratio exact
        return nxt, Report(
            iterations=int(row["iterations"]),
            residual0=1.0,
            residual=float(row["residual_ratio"]),
            potential=math.nan,
            seconds=float(row["seconds"]),
            fallback_iterations=1 if row["fell_back"] else 0,
        )

    return step


def _occupant(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    values = OCCUPANT | {
        "clearance": params["clearance"] * 1e-3,
        "inflator_mass": params["inflator_mass"] * 1e-3,
        "fill_time": params["fill_time"] * 1e-3,
        "delta_v": params["delta_v"],
        "peak_g": params["peak_g"],
        "chest_excursion": params["chest_excursion"] * 1e-3,
        "substeps": SUBSTEPS,
        "steps": 80,  # 40 ms from 30 ms after the crash
    }
    return run_problem(
        spec,
        params,
        level,
        progress,
        problem="airbag/occupant",
        problem_params=values,
        stepper=_step,
        every=SUBSTEPS,
        prepare=lambda problem: _float64(problem.initial()),
        fields=[
            Out("displacement", "mm", scale=1e3),
            Out("membrane_tension", "kN/m", scale=1e-3),
            Out("max_stretch", ""),
            Out("contact_force", "N"),
        ],
        signals=[
            Out("airbag/pressure", "kPa", source="pressure_kpa"),
            Out("airbag/volume", "L", source="volume_l"),
            Out("occupant/head_force", "N", source="head_force_n"),
            Out("occupant/torso_force", "N", source="torso_force_n"),
            Out("occupant/head_acceleration", "g", source="head_accel_g"),
            Out("occupant/head_excursion", "mm", source="head_excursion_mm"),
            Out("occupant/head_hub_clearance", "mm", source="head_hub_clearance_mm"),
        ],
    )


AIRBAG = ExampleSpec(
    id="airbag",
    title="Occupant loading a driver airbag",
    summary="An occupant's head and thorax load a venting driver airbag in a frontal crash.",
    description=(
        "Head and thorax of an occupant move into an inflated, venting driver airbag during a "
        "frontal crash. Change the occupant's offset, the inflator and the crash pulse; the "
        "shipped learned solver runs four substeps per 0.5 ms time step."
    ),
    params=(
        Param(
            "clearance",
            "Occupant offset",
            "mm",
            "float",
            10.0,
            min=0.0,
            max=30.0,
            step=1.0,
            help="Gap between the head and the cushion when the run starts.",
        ),
        Param(
            "inflator_mass", "Inflator gas mass", "g", "float", 50.0, min=35.0, max=65.0, step=1.0
        ),
        Param(
            "fill_time",
            "Inflator fill time",
            "ms",
            "float",
            30.0,
            min=20.0,
            max=40.0,
            step=1.0,
            help="Gas mass over fill time is the inflator's mass rate.",
        ),
        Param(
            "delta_v",
            "Crash pulse: velocity change",
            "m/s",
            "float",
            15.6,
            min=11.0,
            max=17.0,
            step=0.1,
        ),
        Param(
            "peak_g",
            "Crash pulse: peak deceleration",
            "g",
            "float",
            35.0,
            min=25.0,
            max=45.0,
            step=1.0,
        ),
        Param(
            "chest_excursion",
            "Belted chest excursion",
            "mm",
            "float",
            140.0,
            min=80.0,
            max=200.0,
            step=5.0,
        ),
    ),
    levels=(
        Level("coarse", "Coarse: 12-cell cushion", {"cells": 12, "occupant_resolution": 7}, 854.0),
        Level(
            "medium",
            "Medium: 16-cell cushion (trained)",
            {"cells": 16, "occupant_resolution": 9},
            1641.0,
        ),
        Level("fine", "Fine: 24-cell cushion", {"cells": 24, "occupant_resolution": 11}, 3227.0),
    ),
    default_level="coarse",
    fields=("displacement", "membrane_tension", "max_stretch", "contact_force"),
    signals=(
        "airbag/pressure",
        "airbag/volume",
        "occupant/head_force",
        "occupant/torso_force",
        "occupant/head_acceleration",
        "occupant/head_excursion",
        "occupant/head_hub_clearance",
    ),
    look={
        **looks(cushion="fabric", head="dummy_vinyl", torso="dummy_vinyl", hub="black_plastic"),
        **looks(**{f"rim{i}": "rubber" for i in range(10)}),
    },
    model=AIRBAG_MODEL,
    runner=_occupant,
    extension="frontier-nedo-airbag",
)


def examples() -> list[ExampleSpec]:
    """The examples of ``frontier-nedo-airbag`` (the ``frontier.examples`` entry point):
    none, :data:`AIRBAG` is withdrawn (see the module's text)."""
    return []
