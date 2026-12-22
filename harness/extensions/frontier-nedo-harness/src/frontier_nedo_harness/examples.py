# SPDX-License-Identifier: Apache-2.0
"""The interactive example of the harness extension: a body-to-door bundle through the hinge
gap while the door opens and closes (``frontier.examples`` entry point).

The routing is ``examples/door_harness.json`` (shipped as ``routings/door_harness.json``),
solved with Ando's cubic barrier at one cable radius (``contact: cubic``, ``gap_ratio`` 1), as
the model was trained. Each step is learned updates only (:func:`door_step`): at least 10, then
until the step's forces balance to 1e-4 of its load, at most 300, with the state in float64;
no step is handed to a classical solver. The barrier holds a
contacting cable off a part by up to one radius, so clearances below the barrier width
(``harness/contact_barrier_mm``) read as contact.

Estimated run times (``est_seconds_gpu``) are CPU measurements scaled by 0.5 for a GPU worker:
the wall time of the default level baked on an Apple M1 Max (4 threads, on a machine heavily
shared with other jobs), the other levels scaled by their unknowns (by their step count where
only the time step changes). Estimates, not GPU measurements.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from importlib.resources import files
from typing import Any

from frontier.examples import ExampleSpec, Level, ModelRef, Param, Rollout
from frontier.examples.capture import Out
from frontier.solvers import Acceptance, solve
from frontier_nedo.examples import looks, run_problem
from frontier_nedo.web import WebSetup

from .routing import motion_profile

HARNESS_MODEL = ModelRef("frontier_nedo_harness", "models/harness.pt")
ROUTING = "routings/door_harness.json"

#: the door step: learned updates only, force balance to ``acceptance_ratio`` of the step's load
DOOR_STEP = {"iterations": 10, "max_iterations": 300, "acceptance_ratio": 1e-4}


def door_step(model: Any) -> Callable[[Any, Any], Any]:
    """The learned step of the door example (:data:`DOOR_STEP`), as measured on the 1200-step
    door rollout against the float64 reference: no fallback, adaptive updates, float64 state."""
    acceptance = Acceptance(ratio=DOOR_STEP["acceptance_ratio"])

    def step(problem: Any, state: Any) -> Any:
        return solve(
            model,
            problem,
            state,
            iterations=int(DOOR_STEP["iterations"]),
            acceptance=acceptance,
            max_iterations=int(DOOR_STEP["max_iterations"]),
            precise=True,
        )

    step.settings = {  # type: ignore[attr-defined]  (read by exports of the example)
        "iterations": DOOR_STEP["iterations"],
        "fallback": None,
        "fallback_iterations": 200,
        "max_iterations": DOOR_STEP["max_iterations"],
        "acceptance": "force",
        "acceptance_ratio": DOOR_STEP["acceptance_ratio"],
        "precise": True,
    }
    return step


def door_routing(params: dict[str, Any], spacing_mm: float) -> dict[str, Any]:
    """The door routing with the example's inputs applied (lengths in mm, as in the file)."""
    spec = json.loads((files("frontier_nedo_harness") / ROUTING).read_text(encoding="utf-8"))
    spec = copy.deepcopy(spec)
    spec["motions"]["door"]["angle_deg"] = float(params["door_angle"])
    spec["sections"]["door_bundle"]["diameter"] = float(params["diameter"])
    cable = spec["cables"][0]
    cable["slack"] = float(params["slack"])
    clips = {c["name"]: c for c in spec["clips"]}
    clips["pillar_clip"]["at"][0] = float(params["pillar_clip"])
    clips["door_clip"]["at"][0] = float(params["door_clip"])
    spec["simulation"]["spacing"] = float(spacing_mm)
    return spec


def _door(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    routing = door_routing(params, float(level.params["spacing_mm"]))
    motion = routing["motions"]["door"]
    angle = float(motion["angle_deg"])
    profile = motion_profile(
        str(motion.get("profile", "cycle")),
        float(motion["period"]),
        float(motion.get("delay", 0.0)),
        float(motion.get("hold", 0.0)),
    )
    lv = Level(
        level.name,
        level.label,
        {k: v for k, v in level.params.items() if k != "spacing_mm"},
        level.est_seconds_gpu,
    )
    return run_problem(
        spec,
        params,
        lv,
        progress,
        problem="harness/route",
        problem_params={"routing": routing, "contact": "cubic", "gap_ratio": 1.0},
        stepper=door_step,
        fields=[
            Out("displacement", "mm", scale=1e3),
            # bend radius over the allowed one: under 1 is the violation, so the colour map
            # saturates at 3 and gives most of its range to values near and under 1
            Out("bend_radius_ratio", "", diverging=True, centre=1.0, display_max=3.0),
            Out("axial_force", "N"),
            Out("clip_load", "N"),
            Out("obstacle_contact_force", "N"),
        ],
        signals=[
            Out("door/angle", "deg", source=lambda _v, t: angle * profile(t)),
            Out("harness/min_clearance", "mm", source="harness/min_clearance_mm"),
            Out("harness/min_bend_radius_ratio", ""),
            Out("harness/max_clip_load", "N", source="harness/max_clip_load_n"),
            Out("harness/max_axial_force", "N", source="harness/max_axial_force_n"),
            Out("harness/contact_force", "N", source="harness/contact_force_n"),
            Out("harness/contact_barrier", "mm", source="harness/contact_barrier_mm"),
        ],
    )


#: in the browser: the opening angle moves the door (its pose and the door clip are inputs of
#: the step, over a grid of angles); the bundle's slack, diameter and clip positions change
#: the cable's mesh and stay at their defaults. The browser runtime takes a fixed number of
#: updates per step: 40, with the classical step past a ratio of 0.05
DOOR_WEB = WebSetup(
    levels=("coarse", "medium", "fine"),
    schedule={"door_angle": 13},
    iterations=40,
    fallback=0.05,
)


DOOR_HARNESS = ExampleSpec(
    id="door-harness",
    title="Door harness through the hinge",
    summary="A wire harness runs through a car door's hinge while the door opens and closes.",
    description=(
        "A 12 mm wire bundle runs from the A-pillar through the hinge gap into the door, held "
        "by two clips, while the door opens and closes in 2 s. Change the opening angle, the "
        "bundle's slack and diameter and where the clips sit; watch clearance, clip loads and "
        "the bend radius against its minimum."
    ),
    params=(
        Param(
            "door_angle", "Door opening angle", "deg", "float", 65.0, min=45.0, max=75.0, step=1.0
        ),
        Param(
            "slack",
            "Bundle slack",
            "length / clip distance",
            "float",
            1.25,
            min=1.1,
            max=1.4,
            step=0.01,
            help="Cable length over the straight distance between its "
            "ends; sets the bundle's length.",
        ),
        Param("diameter", "Bundle diameter", "mm", "float", 12.0, min=8.0, max=16.0, step=0.5),
        Param(
            "pillar_clip",
            "Pillar clip position",
            "mm",
            "float",
            -100.0,
            min=-140.0,
            max=-40.0,
            step=5.0,
            help="x of the clip on the A-pillar (hinge axis at 0).",
        ),
        Param(
            "door_clip",
            "Door clip position",
            "mm",
            "float",
            130.0,
            min=60.0,
            max=190.0,
            step=5.0,
            help="x of the clip on the door (hinge axis at 0).",
        ),
    ),
    levels=(
        Level("coarse", "Coarse: 18 mm segments", {"spacing_mm": 18.0}, 99.0),
        Level("medium", "Medium: 12 mm segments (the routing file's)", {"spacing_mm": 12.0}, 147.0),
        Level("fine", "Fine: 8 mm segments", {"spacing_mm": 8.0}, 217.0),
    ),
    default_level="medium",
    fields=(
        "displacement",
        "bend_radius_ratio",
        "axial_force",
        "clip_load",
        "obstacle_contact_force",
    ),
    signals=(
        "door/angle",
        "harness/min_clearance",
        "harness/min_bend_radius_ratio",
        "harness/max_clip_load",
        "harness/max_axial_force",
        "harness/contact_force",
        "harness/contact_barrier",
    ),
    look=looks(
        harness="conduit", a_pillar="painted_body", door_panel="painted_body", hinge_pin="steel"
    ),
    model=HARNESS_MODEL,
    runner=_door,
    extension="frontier-nedo-harness",
    web=DOOR_WEB.export(),
)


def examples() -> list[ExampleSpec]:
    """The examples of ``frontier-nedo-harness`` (the ``frontier.examples`` entry point)."""
    return [DOOR_HARNESS]
