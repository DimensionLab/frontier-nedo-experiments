# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the hybrid FSI scenarios: air density, wind direction, the vortex-lattice
pressure on a structured sheet, and attaching a scenario's physics to a field model."""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo.energy import StepContext
from frontier_nedo.pressure import PressureModel

from .panel import vortex_lattice

RHO_AIR = 1.225  # kg/m^3, ISA sea level


def wind_vector(incidence_deg: float) -> tuple[float, float, float]:
    a = math.radians(incidence_deg)
    return (math.cos(a), 0.0, -math.sin(a))


class PanelPressure:
    """Vortex-lattice pressure on a structured sheet from :func:`grid_sheet`.

    ``grid`` (nc + 1, ns + 1) holds the vertex index of every grid node (chord first). Each
    quad's pressure jump goes to both of its triangles. The dynamic pressure uses the control
    ``wind_speed`` (default ``speed``).
    """

    def __init__(
        self,
        grid: torch.Tensor,
        triangles: torch.Tensor,
        incidence_deg: float,
        *,
        speed: float = 10.0,
        rho: float = RHO_AIR,
    ) -> None:
        self.grid, self.speed, self.rho = grid, speed, rho
        self.incidence_deg = incidence_deg
        self.wind = torch.tensor(wind_vector(incidence_deg), dtype=torch.float64)
        self.quad_of_triangle = _quad_of_triangle(grid, triangles)

    def dcp(self, shape: torch.Tensor) -> torch.Tensor:
        """Pressure-jump coefficient per triangle (along the quad normal) on ``shape``. The
        panel method runs in float64 on the CPU, whatever device the structure is on."""
        result = vortex_lattice(shape.detach().cpu().double()[self.grid.cpu()], self.wind)
        return result["dcp"][self.quad_of_triangle.cpu()]

    def pressure_on(
        self, shape: torch.Tensor, triangles: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        u = float(ctx.controls.get("wind_speed", self.speed))
        return (0.5 * self.rho * u * u * self.dcp(shape)).to(shape)

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        raise NotImplementedError("the panel method needs the whole surface (pressure_on)")


def attach_physics(model: Any, physics: PressureModel, **conditions: float) -> None:
    """Give a field model (:class:`.surrogate.SurrogatePressure`) the scenario's physics
    pressure model as its fallback and the scenario's values of the model's conditions."""
    if getattr(model, "fallback", "") is None:
        model.fallback = physics
    known = getattr(model, "conditions", None)
    if isinstance(known, dict):
        known.update({k: float(v) for k, v in conditions.items() if k in known})


def _quad_of_triangle(grid: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """Quad index (row-major over the grid's cells) of each triangle."""
    nc, ns = grid.shape[0] - 1, grid.shape[1] - 1
    node_row = torch.empty(int(grid.max()) + 1, dtype=torch.long)
    node_col = torch.empty_like(node_row)
    rows, cols = torch.meshgrid(torch.arange(nc + 1), torch.arange(ns + 1), indexing="ij")
    node_row[grid.flatten()] = rows.flatten()
    node_col[grid.flatten()] = cols.flatten()
    t = triangles.cpu()
    i = node_row[t].min(1).values.clamp_max(nc - 1)
    j = node_col[t].min(1).values.clamp_max(ns - 1)
    return i * ns + j
