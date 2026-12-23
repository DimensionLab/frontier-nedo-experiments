# SPDX-License-Identifier: Apache-2.0
"""Driver airbag deployment and occupant soft-tissue contact for the Neural Deformation
Optimizer (``frontier-nedo``).

Problems (collection ``airbag``): ``airbag/inflation``, ``airbag/deploy``,
``airbag/occupant``, ``airbag/out_of_position`` and ``airbag/dummy`` (a belted, seated,
articulated occupant dummy; see :mod:`.dummy`). Build one with fixed parameters:

    from frontier_nedo_airbag import Setup, build
    problem = build(Setup(hub_distance=0.3))

or through the registry: ``frontier.solvers.build_problem("airbag/deploy", params)``.
"""

from __future__ import annotations

from .dummy import DummySetup, build_dummy
from .gas import InflatorVentGas
from .report import screening
from .scenarios import PROBLEMS, Setup, build

__all__ = [
    "PROBLEMS",
    "DummySetup",
    "InflatorVentGas",
    "Setup",
    "build",
    "build_dummy",
    "screening",
]
__version__ = "0.1.0"
