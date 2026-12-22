# SPDX-License-Identifier: Apache-2.0
"""Vented cushion gas: uniform pressure, ideal gas at one effective temperature.

With ``Q = p V = m R T`` held at its start-of-step value, one step's gas potential is

    E(V) = -Q ln(V / V_ref) + p_amb (V - V_ref),        -dE/dV = Q / V - p_amb,

the gauge pressure. ``V_ref`` is the volume at the start of the step, so the potential is
near zero and relative energy drops during training mean something. After the step ``Q``
advances explicitly: plus the inflator mass delivered over the step (a smoothstep ramp, the
fill curve), minus the vent outflow at the start-of-step pressure. The vent is an isentropic
orifice, choked while ``p / p_amb`` exceeds ``((gamma + 1) / 2)^(gamma / (gamma - 1))``
(1.89 for ``gamma = 1.4``).

Not modelled: gas jets and gas dynamics inside the cushion, fabric leakage, heat loss beyond
the fixed effective temperature, back flow through the vents.

The gas state is not a position: it is the problem's auxiliary state ``gas/q`` (see
``frontier.solvers.Problem.aux_state``), ``[Q at the start of the step, Q during the step]``.
The potential reads it frozen; once a step has converged, :meth:`InflatorVentGas.advance`
computes the next step's values from the converged volume and the time input ``t`` (the
inflator curve and the vent outflow as tensor operations, so a deployed step carries it).

In the displacement form (``Problem.use_displacement``) the volume is summed from corners
relative to the rest centroid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from frontier.solvers import AuxSpec
from frontier_nedo.energy import StepContext, cached, log1p_tail

AUX = "gas/q"

P_AMBIENT = 101_325.0  # Pa
R_GAS = 297.0  # J/(kg K), nitrogen-dominated pyrotechnic gas


def orifice_mass_flow(
    p: float, p_amb: float, area: float, cd: float, gamma: float, r_gas: float, t_gas: float
) -> float:
    """Mass flow (kg/s) of an ideal gas through an orifice from ``p`` to ``p_amb`` (Pa)."""
    if p <= p_amb or area <= 0.0:
        return 0.0
    g = gamma
    critical = ((g + 1.0) / 2.0) ** (g / (g - 1.0))
    rho_term = p * math.sqrt(g / (r_gas * t_gas))
    if p / p_amb >= critical:
        return cd * area * rho_term * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    ratio = p_amb / p
    psi = math.sqrt(2.0 / (g - 1.0) * (ratio ** (2.0 / g) - ratio ** ((g + 1.0) / g)))
    return cd * area * rho_term * psi


def smoothstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def orifice_mass_flow_tensor(
    p: torch.Tensor, p_amb: float, area: float, cd: float, gamma: float, r_gas: float, t_gas: float
) -> torch.Tensor:
    """:func:`orifice_mass_flow` of a tensor pressure, from tensor operations only."""
    if area <= 0.0:
        return torch.zeros_like(p)
    g = gamma
    critical = ((g + 1.0) / 2.0) ** (g / (g - 1.0))
    rho_term = p * math.sqrt(g / (r_gas * t_gas))
    choked = cd * area * rho_term * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    ratio = (p_amb / p.clamp_min(p_amb)).clamp(max=1.0)
    psi2 = 2.0 / (g - 1.0) * (ratio ** (2.0 / g) - ratio ** ((g + 1.0) / g))
    subsonic = cd * area * rho_term * psi2.clamp_min(0.0).sqrt()
    flow = torch.where(p / p_amb >= critical, choked, subsonic)
    return torch.where(p > p_amb, flow, torch.zeros_like(p))


def enclosed_volume(x: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """Volume (m^3) inside a closed, outward-wound triangle surface."""
    c = x[triangles]
    return (c[:, 0] * torch.linalg.cross(c[:, 1], c[:, 2])).sum() / 6.0


class InflatorVentGas:
    """Vented cushion gas with an inflator fill curve. Units: SI (Pa, m^3, kg, s, K)."""

    name = "gas"
    displacement = True
    load = True  # the gas pressure drives the cushion: counts in the step's load scale

    def __init__(
        self,
        triangles: torch.Tensor,
        *,
        initial_volume: float,
        initial_pressure: float = P_AMBIENT,
        inflator_mass: float,
        fill_time: float,
        fire_time: float = 0.0,
        vent_area: float,
        vent_cd: float = 0.65,
        gas_temperature: float = 600.0,
        r_gas: float = R_GAS,
        gamma: float = 1.4,
        p_ambient: float = P_AMBIENT,
        min_volume: float = 1e-4,
        dt: float | None = None,
    ) -> None:
        self.triangles = triangles
        self.q0 = initial_pressure * initial_volume
        self.inflator_mass, self.fill_time, self.fire_time = inflator_mass, fill_time, fire_time
        self.vent_area, self.vent_cd = vent_area, vent_cd
        self.t_gas, self.r_gas, self.gamma, self.p_amb = gas_temperature, r_gas, gamma, p_ambient
        self.min_volume = min_volume
        self.rt = r_gas * gas_temperature
        self.initial_volume = initial_volume
        # the problem's step length, for the gas state of the first step
        self.dt = dt

    # -- inflator and vent ---------------------------------------------------------------------

    def inflator_mass_at(self, t: float) -> float:
        """Gas mass (kg) delivered by time ``t``: the fill curve, a smoothstep over
        ``fill_time`` from ``fire_time``."""
        if self.fill_time <= 0.0:
            return self.inflator_mass if t >= self.fire_time else 0.0
        return self.inflator_mass * smoothstep((t - self.fire_time) / self.fill_time)

    def inflator_mass_tensor(self, t: torch.Tensor) -> torch.Tensor:
        """:meth:`inflator_mass_at` of a tensor time."""
        if self.fill_time <= 0.0:
            return torch.where(t >= self.fire_time, self.inflator_mass, 0.0).to(t.dtype)
        s = ((t - self.fire_time) / self.fill_time).clamp(0.0, 1.0)
        return self.inflator_mass * s * s * (3.0 - 2.0 * s)

    def vent_mass_flow(self, pressure: float) -> float:
        return orifice_mass_flow(
            pressure, self.p_amb, self.vent_area, self.vent_cd, self.gamma, self.r_gas, self.t_gas
        )

    def volume(self, x: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
        """Enclosed volume of unknowns ``x``; with an origin, from corners relative to the rest
        centroid (the same sum for a closed surface, without products of 1 m coordinates)."""
        if ctx is None or ctx.origin is None:
            return enclosed_volume(x, self.triangles)

        def centred() -> torch.Tensor:
            assert ctx.origin is not None
            rest = ctx.origin[self.triangles]
            return (rest - rest.reshape(-1, 3).mean(0)).to(x.dtype)

        c = cached(self, "centred", ctx, x.dtype, centred) + x[self.triangles]
        return (c[:, 0] * torch.linalg.cross(c[:, 1], c[:, 2])).sum() / 6.0

    # -- the gas state (auxiliary state of the problem) -----------------------------------------

    def aux_state(self) -> dict[str, AuxSpec]:
        return {AUX: AuxSpec((2,))}

    def _next_q(
        self, q_start: torch.Tensor, volume: torch.Tensor, t: torch.Tensor, h: float
    ) -> torch.Tensor:
        """Q during the step from ``t`` to ``t + h`` that starts at ``q_start`` and ``volume``:
        plus the inflator mass delivered, minus the vent outflow at the start pressure."""
        p = q_start / volume.clamp_min(self.min_volume)
        vent = orifice_mass_flow_tensor(
            p, self.p_amb, self.vent_area, self.vent_cd, self.gamma, self.r_gas, self.t_gas
        )
        inflow = self.inflator_mass_tensor(t + h) - self.inflator_mass_tensor(t)
        return (q_start + self.rt * (inflow - h * vent)).clamp_min(1e-3 * self.q0)

    def aux_initial(self) -> dict[str, torch.Tensor]:
        if self.dt is None:
            raise ValueError("InflatorVentGas.dt is not set: the scenario gives the step length")
        f64 = torch.float64
        # on the cushion's device: advance() joins this state with values computed from x
        dev = self.triangles.device
        t0 = torch.zeros((), dtype=f64, device=dev)
        q_start = self.q0 + self.rt * self.inflator_mass_tensor(t0)
        volume = torch.tensor(self.initial_volume, dtype=f64, device=dev)
        q = self._next_q(q_start, volume, t0, self.dt)
        return {AUX: torch.stack([q_start, q])}

    def advance(
        self,
        aux: Mapping[str, torch.Tensor],
        x: torch.Tensor,
        ctx: StepContext,
        inputs: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """The next step's state: it starts at this step's ``Q`` and the converged volume."""
        q = aux[AUX]
        q_start = q[1]
        volume = self.volume(x, ctx).to(q.dtype)
        t = inputs["t"].to(q.dtype)
        return {AUX: torch.stack([q_start, self._next_q(q_start, volume, t, ctx.h)])}

    def step_q(self, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        """``(Q at the start of the step, Q during the step)`` in joules (= Pa m^3)."""
        q = ctx.aux[AUX]
        return q[0], q[1]

    def pressure(
        self, x: torch.Tensor, ctx: StepContext, *, at_start: bool = False
    ) -> torch.Tensor:
        """Absolute pressure (Pa) of the gas at unknowns ``x``."""
        q_start, q_end = self.step_q(ctx)
        v = self.volume(x.detach(), ctx).clamp_min(self.min_volume)
        return (q_start if at_start else q_end).to(v.dtype) / v

    def _rest(self, ctx: StepContext, dtype: torch.dtype) -> tuple[torch.Tensor, float]:
        """Rest corners relative to their centroid (per triangle, ``dtype``) and the rest
        volume (float64)."""

        def make() -> tuple[torch.Tensor, float]:
            assert ctx.origin is not None
            rest = ctx.origin[self.triangles]
            r = rest - rest.reshape(-1, 3).mean(0)
            return r.to(dtype), float((r[:, 0] * torch.linalg.cross(r[:, 1], r[:, 2])).sum() / 6)

        return cached(self, "rest", ctx, dtype, make)

    def _change(self, u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """``V(rest + u) - V(rest)`` without subtracting two volumes:
        ``[c0 c1 c2] - [r0 r1 r2] = [u0 c1 c2] + [r0 u1 c2] + [r0 r1 u2]``."""
        d = u[self.triangles]
        c = r + d
        cross = torch.linalg.cross
        t = (d[:, 0] * cross(c[:, 1], c[:, 2])).sum(-1)
        t = t + (r[:, 0] * cross(d[:, 1], c[:, 2])).sum(-1)
        t = t + (r[:, 0] * cross(r[:, 1], d[:, 2])).sum(-1)
        return t.sum() / 6.0

    def _energy_displacement(
        self, u: torch.Tensor, ctx: StepContext, q: torch.Tensor
    ) -> torch.Tensor:
        """The step potential in gauge form. With ``w = (V - V_ref) / V_ref`` and
        ``c = Q - p_amb V_ref``, ``E = -c log1p(w) - p_amb V_ref (log1p(w) - w)``: its
        derivative is ``-(Q / V - p_amb) dV`` with the gauge pressure formed from terms that
        do not cancel, so float32 keeps it to its own precision (the absolute pressure,
        about ten times larger, is never rounded)."""
        r, v0 = self._rest(ctx, u.dtype)
        r64, _ = self._rest(ctx, torch.float64)
        dt = u.dtype
        v_ref = (v0 + self._change(ctx.x_prev.detach().double(), r64)).clamp_min(self.min_volume)
        q64 = q.double()
        # (V - V_ref) / V_ref, with the float64 parts formed before rounding to u's dtype
        w = self._change(u, r) * (1.0 / v_ref).to(dt) - ((v_ref - v0) / v_ref).to(dt)
        c = (q64 - self.p_amb * v_ref).to(dt)
        floor_w = (self.min_volume / v_ref - 1.0).to(dt)
        ws = torch.maximum(w, floor_w)
        e = -c * torch.log1p(ws) - (self.p_amb * v_ref).to(dt) * log1p_tail(ws)
        # below the minimum volume the potential continues linearly (finite gradient)
        slope = ((q64 / self.min_volume - self.p_amb) * v_ref).to(dt)
        return e + torch.where(w < floor_w, -(w - ws) * slope, torch.zeros_like(w))

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        _, q = self.step_q(ctx)
        if ctx.origin is not None:
            return self._energy_displacement(x, ctx, q)
        q = q.to(x.dtype)
        v_ref = self.volume(ctx.x_prev.detach(), ctx).clamp_min(self.min_volume).to(x.dtype)
        v = self.volume(x, ctx)
        vm = self.min_volume
        vs = v.clamp_min(vm)
        # below the minimum volume the potential continues linearly (finite gradient)
        gas = -q * torch.log(vs / v_ref) - q * (v - vs) / vm
        return gas + self.p_amb * (v - v_ref)
