# SPDX-License-Identifier: Apache-2.0
"""Outputs of an airbag simulation: contact forces, per-vertex fields, screening values."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from frontier_nedo.contact import ObstacleContact, PairContact, closest_on_triangle
from frontier_nedo.energy import StepContext, _per_vertex, safe_norm
from frontier_nedo.mesh import Scene


def pair_contact_energy(
    contact: PairContact, x: torch.Tensor, keep: torch.Tensor | None = None
) -> torch.Tensor:
    """Penalty energy (J) of the vertex-triangle pairs of ``contact`` (optionally a subset,
    as a mask). Pairs given as graph inputs count while active. Tensor operations only."""
    v, f = contact.vt
    if v.numel() == 0:
        return x.new_zeros(())
    weight = x.new_ones(v.shape[0])
    if keep is not None:
        weight = weight * keep.to(x.dtype)
    if contact.listed:
        weight = weight * contact.vt_active.to(x.dtype)
    q = closest_on_triangle(x[v], *(x[contact.triangles[f]].unbind(1)))
    d = safe_norm(x[v] - q)
    return contact.k * (weight * (contact.r - d).clamp_min(0).pow(3)).sum()


def contact_force_on(
    contact: PairContact,
    x: torch.Tensor,
    body_id: torch.Tensor,
    target: int,
    other: int | None = None,
) -> torch.Tensor:
    """Resultant pair-contact force (N, 3-vector) on body ``target`` from body ``other``
    (any body when None). Uses the candidate pairs of the last detection."""
    v, f = contact.vt
    if v.numel() == 0:
        return x.new_zeros(3)
    bv, bt = body_id[v], body_id[contact.triangles[f, 0]]
    if other is None:
        keep = (bv == target) | (bt == target)
    else:
        keep = ((bv == target) & (bt == other)) | ((bv == other) & (bt == target))
    with torch.enable_grad():
        xr = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(pair_contact_energy(contact, xr, keep), xr)
    return -g[body_id == target].sum(0)


class AirbagReport:
    """Zero-energy term that adds per-vertex outputs: contact force (N), largest principal
    stretch of the soft tissue, fabric tension proxy (N/m: ``E t`` times the largest edge
    strain)."""

    name = "report"

    def __init__(
        self,
        scene: Scene,
        *,
        tissue_tets: torch.Tensor,
        membrane_triangles: torch.Tensor,
        membrane_stiffness: float,
        contacts: Sequence[PairContact],
        obstacle_contacts: Sequence[ObstacleContact],
    ) -> None:
        self.scene = scene
        self.tets = tissue_tets
        if tissue_tets.numel():
            c = scene.rest[tissue_tets]
            self.dm_inv = torch.linalg.inv((c[:, 1:] - c[:, :1]).transpose(1, 2).double())
        self.membrane_triangles = membrane_triangles
        self.et = membrane_stiffness
        self.contacts, self.obstacle_contacts = list(contacts), list(obstacle_contacts)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return x.new_zeros(())

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        force = x.new_zeros(x.shape)
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            e = xr.new_zeros(())
            for c in self.contacts:
                e = e + pair_contact_energy(c, xr)
            for c in self.obstacle_contacts:
                d = c.distances(xr, ctx)
                e = e + c.k * (c.r - d).clamp_min(0).pow(3).sum()
            if e.requires_grad:
                (g,) = torch.autograd.grad(e, xr)
                force = -g
        out["contact_force"] = force.norm(dim=-1)
        if self.tets.numel():
            cx = x[self.tets].double()
            f = (cx[:, 1:] - cx[:, :1]).transpose(1, 2) @ self.dm_inv.to(cx.device)
            stretch = torch.linalg.svdvals(f)[:, 0].to(x.dtype)
            out["tissue_max_stretch"] = _per_vertex(self.scene, self.tets, stretch)
        tri = self.membrane_triangles
        if tri.numel():
            rest, now = self.scene.rest[tri].to(x.dtype), x[tri]
            r_edges = rest[:, [1, 2, 0]] - rest
            n_edges = now[:, [1, 2, 0]] - now
            strain = (n_edges.norm(dim=-1) / r_edges.norm(dim=-1).clamp_min(1e-12) - 1.0).amax(-1)
            out["membrane_tension"] = _per_vertex(self.scene, tri, self.et * strain.clamp_min(0.0))
        return out


# Screening values: peak of a signal and when it happens. ``min_`` entries take the minimum.
PEAKS = (
    ("pressure_kpa", "peak_pressure_kpa"),
    ("volume_l", "peak_volume_l"),
    ("deploy_depth_mm", "peak_deploy_depth_mm"),
    ("head_force_n", "peak_head_force_n"),
    ("torso_force_n", "peak_torso_force_n"),
    ("head_accel_g", "peak_head_accel_g"),
    ("head_excursion_mm", "peak_head_excursion_mm"),
)


def screening(
    signals: Mapping[str, Sequence[float]], times: Sequence[float], *, contact_radius: float
) -> dict[str, float]:
    """Screening values of one rollout under ``airbag/``: peaks and their times (ms), the
    smallest head-to-hub clearance and whether the head bottomed out on the hub."""
    t = np.asarray(times, dtype=np.float64)
    out: dict[str, float] = {}
    for key, name in PEAKS:
        values = np.asarray(signals.get(key, []), dtype=np.float64)
        if values.size == 0 or not np.isfinite(values).any():
            continue
        i = int(np.nanargmax(values))
        out[f"airbag/{name}"] = float(values[i])
        out[f"airbag/{name}_time_ms"] = 1e3 * float(t[i]) if i < t.size else math.nan
    clearance = np.asarray(signals.get("head_hub_clearance_mm", []), dtype=np.float64)
    if clearance.size:
        smallest = float(np.nanmin(clearance))
        out["airbag/min_head_hub_clearance_mm"] = smallest
        # the head is on the hub when the fabric between them is pressed to two layers
        out["airbag/bottoming_out"] = float(smallest < 4.0 * contact_radius * 1e3)
    return out


def compare(
    candidate: Mapping[str, float], reference: Mapping[str, float]
) -> dict[str, dict[str, Any]]:
    """Screening values side by side with the relative error of the candidate."""
    out: dict[str, dict[str, Any]] = {}
    for key, ref in reference.items():
        if key not in candidate or key.endswith("_time_ms"):
            continue
        value = candidate[key]
        rel = (value - ref) / abs(ref) if abs(ref) > 1e-12 else math.nan
        out[key] = {"reference": ref, "value": value, "relative_error": rel}
    return out
