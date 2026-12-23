# SPDX-License-Identifier: Apache-2.0
"""``airbag/dummy``: a driver airbag against an articulated, belted, seated occupant dummy.

The occupant is a data asset: an articulation (URDF, MJCF or USD) with a joint sidecar
(``joints.yaml``), placed in a scene file (seat, floor, toe pan, knee bolster, steering rim)
read by :func:`frontier_nedo.scene.load`, plus two airbag files: the scene's airbag setup
(``<scene>.airbag.yaml``: steering wheel, belts, hands, which links each padded surface
pushes) and the occupant's data (``occupant.yaml``: chest, landmarks, neck stiffening,
looks). The shipped one is the seated occupant dummy (generic 50th-percentile male),
``assets/driver_seat.yaml`` with ``assets/dummy/dummy.urdf``; it is our own geometry from
public anthropometry, it is not certified and it is not correlated to any physical dummy.
Parameter ``occupant`` takes another articulation (seated in the shipped seat) or another
scene file. Loading articulations needs ``frontier-nedo[articulated]`` (NVIDIA Newton).

The airbag module is a second articulation in the scene (``assets/module/module.urdf``): a
fixed can in front of the retainer plate and a cover of two flaps on hinges at the can's top
and bottom edges, joined by a tear seam across the middle.

With ``start: cover_open`` (the default) the cover's opening motion is prescribed and the
cushion is solved from ignition. Until the inflator fires (``fire_time``) the module is
closed; over the next ``cover_time`` (3 ms) the drawn flaps swing open on their hinges to
``open_angle_deg`` as prescribed motion, and the drawn cushion moves from its pack in the
can to the solved positions. In the solve the flaps stand open from the start, as fixed
obstacles, so the cushion meets no cover. The module is recessed in the wheel: its cover
lies on the hub and the retainer plate one can depth behind it. The cushion starts
accordion-folded just in front of the cover's plane, its centre held on a plate in the
can's mouth, and the inflator's gas enters it at ignition. The occupant is solved from
crash start throughout.

``start: stowed`` simulates the opening itself: the cushion gathered into the can behind the
closed cover (:func:`stow`), woven fabric whose fibres carry tension only
(:class:`frontier_nedo.energy.FabricAnisotropic` with a smooth slack band), a spring holding
the pack until ignition (:class:`PackHold`), the gas tearing the seam (:class:`TearSeam`)
and pushing the hinged flaps open. Its Newton reference stalls as the cover opens (see the
package README, Limitations), so it is not the default. ``start: folded`` keeps the
earlier accordion fold on the hub (it overlaps the recessed can; kept for comparison).

Unknowns
    The cushion's vertices, six frame vertices per rigid link and one sternum node. A link's
    frame (:mod:`frontier_nedo.joints`) sits on its principal axes of inertia with a sixth of
    its mass per vertex, so it carries the link's mass, centre of mass and inertia exactly.
    :class:`frontier_nedo.joints.RigidFrames` keeps each frame rigid, tuned here to
    ``rigid.frequency_hz``: at the airbag's time steps that stiffness is below the vertices'
    inertia ``m / h^2``, so the learned solver sees well-conditioned gradients per vertex
    like any other. A link's pose follows linearly from its vertices.

Energies (all in the incremental potential, so the float64 Newton reference and the learned
solver minimise the same thing)
    Joints: :class:`frontier_nedo.joints.LinearTies` hold each joint's origin and a point on
    its axis together; :class:`frontier_nedo.joints.JointTerms` put the sidecar's spring and
    damping on the joint coordinate, with limits as one-sided barriers. The occupant data
    adds what a sidecar cannot say: a softer extension than flexion and a cubic stiffening
    for the neck (:class:`JointStiffening`).
    Chest: the sternum node on a spring and damper along the thorax's forward axis (stiff
    across it); its compression is the chest deflection. Contact: the cushion's vertices
    against the dummy's collision capsules and spheres (cubic penalty, 6 mm contact radius,
    the sternum plate moves with the sternum); the cushion against the can's walls, the
    retainer plate and the rim, and against the cover flaps (:class:`BoxLinkContact`); the
    dummy's capsules against seat pan, seat back, floor, toe pan, knee bolster, hub and rim
    (spring and damper penalty). Belt:
    a three-point belt as two webbing paths (shoulder, lap) through anchors and points on the
    dummy, one tension per path; the shoulder path pays out above its load limit (the payout
    is auxiliary state, ``Problem.aux_state``). Hands: a force-capped grip spring to the rim.
    Crash pulse: the vehicle-frame pseudo-force on every mass (:class:`FrameAcceleration`);
    the occupant's motion follows from inertia, belt, seat and airbag, nothing is prescribed.

Plausibility ranges this model is checked against (published frontal 56 km/h full-width
rigid-barrier driver results, 50th-percentile dummy, belted with an airbag): head resultant
peak 40-70 g, HIC15 well under the 700 limit, chest deflection 20-50 mm, head contact with
the cushion at about 40-60 ms. Sources: NHTSA NCAP frontal test reports and the FMVSS 208
injury criteria (49 CFR 571.208, S6: HIC15 <= 700, chest deflection <= 63 mm); Kent, Viano
and Crandall, "The field performance of frontal air bags", J. Trauma 2005 (range of belted
driver responses); Eppinger et al., "Development of improved injury criteria for the
assessment of advanced automotive restraint systems - II", NHTSA 1999.

Sources of the dummy's numbers are in ``assets/dummy/README.md``.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from frontier.solvers import AuxSpec
from frontier.solvers.problem import Step
from frontier_nedo import joints as jt
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact
from frontier_nedo.energy import (
    FabricAnisotropic,
    FrameAcceleration,
    HingeBending,
    MembraneNeoHookean,
    StepContext,
    safe_norm,
    stable_lame,
)
from frontier_nedo.mesh import Body
from frontier_nedo.mesh import Scene as Scene_
from frontier_nedo.problem import Problem
from frontier_nedo.scenarios import device_of, pick
from frontier_nedo.scene import Joint, Link, Scene, Shape, load
from frontier_nedo.scene.build import VisualMap

from .gas import P_AMBIENT, InflatorVentGas, enclosed_volume
from .geometry import accordion_fold, cushion_mesh, frame
from .report import AirbagReport
from .scenarios import (
    CONTACT_QUERY,
    CONTACT_RADIUS,
    CONTACT_STIFFNESS,
    FABRIC_POISSON,
    PROBLEMS,
    RETAINER_RADIUS,
    G,
    pulse,
)

F64 = torch.float64
DEFAULT_SETUP = "assets/driver_seat.airbag.yaml"
ARTICULATED = (".urdf", ".xml", ".mjcf", ".usd", ".usda", ".usdc", ".usdz")
# links the steering wheel pushes on (the hands hold the rim and are not pushed off it)
# cushion points closer than this at rest do not touch (PairContact.rest_exclusion) when the
# cushion starts stowed: gathered into the can, points 40 mm apart at rest sit about 8 mm
# apart, outside the contact radius
STOWED_EXCLUSION = 0.04
# cover_open: the cushion's rear panel sits this far in front of the closed cover's plane,
# clear of the open flaps by more than the contact radius
MOUTH_CLEARANCE = 0.02
STARTS = ("cover_open", "stowed", "folded")
RIM_CONTACT_N = 50.0  # N: the head counts as on the steering rim above this spring force
WHEEL_LINKS = ("head", "neck", "thorax", "abdomen", "upper_arm_l", "upper_arm_r")


@dataclass
class DummySetup:
    """Parameters of one airbag/dummy simulation (SI units, angles in degrees)."""

    cushion_radius: float = 0.33
    fabric_et: float = 5e4  # N/m
    fabric_density: float = 0.2  # kg/m^2
    inflator_mass: float = 0.05  # kg
    fill_time: float = 0.03  # s
    gas_temperature: float = 600.0  # K
    vent_diameter: float = 0.035  # m, each of two vents
    delta_v: float = 15.6  # m/s (56 km/h)
    peak_g: float = 35.0
    fire_time: float = 0.015  # s from crash start (time zero) to inflator ignition
    friction: float = 0.4
    # cover_open (prescribed cover opening, cushion solved from ignition) | stowed | folded
    start: str = "cover_open"
    cover_time: float = 0.003  # s from ignition to the cover fully open (cover_open)
    open_angle_deg: float = 180.0  # flap angle once open (cover_open): folded back flat
    fold_compression: float = 0.6
    pleat_columns: int = 1
    seat_track: float = 0.0  # m, seat moved forward (+) or back from the scene's position
    belt_load_limit: float = 4.5e3  # N, shoulder belt
    chest_stiffness_scale: float = 1.0
    cells: int = 16
    # rest shape: a double cone this high (m); 0: 0.10 when stowed (deep enough that the
    # panels of the stowed cushion start apart, see STOWED_EXCLUSION), 0.04 otherwise
    gap: float = 0.0
    fibre_transition: float = 0.02  # strain band over which fabric fibres go slack
    occupant: str = ""  # URDF or scene file; empty: the shipped dummy in the shipped seat
    dt: float = 5e-4
    steps: int = 220


# -- the articulation as nodes ---------------------------------------------------------------------


@dataclass
class Rig:
    """Rigid links as six-node octahedra: index tensors and the constants of their poses.

    A link's own coordinates are the world coordinates at rest, so at rest its origin is
    zero and its map the identity; points on it are given in rest world coordinates."""

    names: list[str]
    nodes: torch.Tensor  # (L, 6) scene indices, order +u0 -u0 +u1 -u1 +u2 -u2
    axes: torch.Tensor  # (L, 3, 3) principal axes at rest (columns)
    half: torch.Tensor  # (L, 3) node distances s_i
    com: torch.Tensor  # (L, 3) centre of mass at rest
    mass: torch.Tensor  # (L,)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def frames(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Origins (L, 3) and linear maps (L, 3, 3): rest position -> current position."""
        p = x[self.nodes]
        d = (p[:, 0::2] - p[:, 1::2]) / (2.0 * self.half.to(x))[..., None]  # (L, 3, 3)
        m = d.transpose(1, 2) @ self.axes.to(x).transpose(1, 2)
        o = p.mean(1) - (m @ self.com.to(x)[..., None])[..., 0]
        return o, m

    def point(
        self, frames: tuple[torch.Tensor, torch.Tensor], link: int, local: torch.Tensor
    ) -> torch.Tensor:
        o, m = frames
        return o[link] + m[link] @ local.to(o)


def link_frame(link: Link) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The six frame vertices (6, 3), principal axes (3, 3, columns) and half lengths (3,)
    of a link (:mod:`frontier_nedo.joints`): mass, centre of mass and inertia exactly."""
    inertia = torch.from_numpy(np.asarray(link.inertia, np.float64))
    axes, half = jt.frame_layout(max(link.mass, 1e-6), inertia, 0.01)
    com = torch.from_numpy(np.asarray(link.com, np.float64))
    return jt.frame_points(com, axes, half), axes, half


def fit_capsule(shape: Shape) -> tuple[np.ndarray, np.ndarray, float]:
    """Axis end points and radius of the capsule through a tessellated collision shape
    (a sphere is a capsule of zero length; a box or mesh gets its bounding capsule)."""
    p = np.asarray(shape.points, np.float64)
    c = p.mean(0)
    if shape.kind == "sphere":
        return c, c, float(np.linalg.norm(p - c, axis=1).max())
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    d = vt[0]
    t = (p - c) @ d
    r = float(np.linalg.norm((p - c) - t[:, None] * d, axis=1).max())
    lo, hi = float(t.min()) + r, float(t.max()) - r
    if hi < lo:
        lo = hi = 0.5 * float(t.min() + t.max())
    return c + lo * d, c + hi * d, r


def articulation(
    joints: list[Joint],
    frames: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    rest: torch.Tensor,
    position_stiffness: float,
    limit_stiffness: float,
) -> tuple[jt.LinearTies | None, jt.JointTerms]:
    """Joint ties and coordinates of an assembly on its link frames, as
    :func:`frontier_nedo.scene.build_problem_from_scene` makes them, with the occupant's own
    penalty stiffnesses. ``frames``: link name -> (vertex ids (6,), com, axes, half)."""
    index_rows: list[list[int]] = []
    weight_rows: list[list[float]] = []
    coords: list[jt.JointCoordinate] = []
    zero = torch.zeros(jt.FRAME, dtype=F64)
    for j in joints:
        if j.type == "free" or j.parent not in frames or j.child not in frames:
            continue
        if j.type not in ("fixed", "revolute", "continuous", "spherical"):
            raise ValueError(f"joint {j.name}: type {j.type!r} is not supported here")
        ia, ca, aa, ha = frames[j.parent]
        ib, cb, ab, hb = frames[j.child]
        length = 0.5 * (float(ha.mean()) + float(hb.mean()))
        o, n = j.origin, j.axis / np.linalg.norm(j.axis)
        m1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        m1 /= np.linalg.norm(m1)
        m2 = np.cross(n, m1)
        pts = torch.from_numpy(np.stack([o, o + length * n, o + length * m1, o + length * m2]))
        wa, wb = jt.frame_weights(pts, ca, aa, ha), jt.frame_weights(pts, cb, ab, hb)
        index = ia.tolist() + ib.tolist()
        ties = [0] if j.type == "spherical" else [0, 1] + ([2] if j.type == "fixed" else [])
        for k in ties:  # the joint origin, a point on the axis, a third point when fixed
            index_rows.append(index)
            weight_rows.append(wa[k].tolist() + (-wb[k]).tolist())
        if j.type == "fixed":
            continue

        def row(wa_: torch.Tensor, wb_: torch.Tensor, lever: float = length) -> torch.Tensor:
            return torch.cat((wa_, wb_)) / lever

        rows = {
            "axis_a": row(wa[1] - wa[0], zero),
            "axis_b": row(zero, wb[1] - wb[0]),
            "ref_a": row(wa[2] - wa[0], zero),
            "ref_b": row(zero, wb[2] - wb[0]),
            "ref2_a": row(wa[3] - wa[0], zero),
            "ref2_b": row(zero, wb[3] - wb[0]),
            "offset": torch.cat((-wa[0], wb[0])),
        }
        coords.append(
            jt.JointCoordinate(
                name=j.name,
                kind=j.type,
                index=torch.tensor(index, dtype=torch.long),
                rows=rows,
                length=1.0,
                stiffness=j.stiffness,
                damping=j.damping,
                rest=j.rest,
                lower=j.lower,
                upper=j.upper,
                swing=j.swing,
                limit_stiffness=limit_stiffness,
                constraint_stiffness=position_stiffness,
            )
        )
    ties = None
    if index_rows:
        ties = jt.LinearTies(
            torch.tensor(index_rows, dtype=torch.long),
            torch.tensor(weight_rows, dtype=F64),
            torch.full((len(index_rows),), position_stiffness, dtype=F64),
            rest,
            label="dummy",
        )
    return ties, jt.JointTerms(coords)


# -- dummy energy terms ----------------------------------------------------------------------------


class JointStiffening:
    """What a joint sidecar cannot say: a different stiffness in extension (negative angle)
    than in flexion, and a quartic stiffening ``cubic / 4 (q - q0)^4`` (moment cubic in the
    angle), on top of the joint's linear spring (:class:`frontier_nedo.joints.JointTerms`)."""

    name = "joint_stiffening"

    def __init__(
        self, coords: list[jt.JointCoordinate], extension: list[float], cubic: list[float]
    ) -> None:
        self.coords, self.extension, self.cubic = coords, extension, cubic

    def moment(self, i: int, q: torch.Tensor) -> torch.Tensor:
        """Restoring moment of the spring and this stiffening (N m), without damping."""
        c = self.coords[i]
        d = q - c.rest
        k = torch.where(d < 0, torch.as_tensor(self.extension[i]), torch.as_tensor(c.stiffness))
        return k.to(q) * d + self.cubic[i] * d.pow(3)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        e = x.new_zeros(())
        for c, kx, k3 in zip(self.coords, self.extension, self.cubic, strict=True):
            d = c.coordinate(x, ctx) - c.rest
            e = e + 0.5 * (kx - c.stiffness) * d.clamp_max(0.0).square() + 0.25 * k3 * d.pow(4)
        return e


class Chest:
    """The sternum node on a spring and damper along the thorax's forward axis."""

    name = "dummy_chest"

    def __init__(self, rig: Rig, spec: dict[str, Any], node: int, scale: float) -> None:
        self.rig, self.node = rig, node
        self.link = rig.index(spec["link"])
        self.point = torch.tensor(spec["point"], dtype=F64)  # rest world coordinates
        self.axis = torch.tensor(spec["axis"], dtype=F64)
        self.lateral = torch.tensor(spec["lateral"], dtype=F64)
        self.k = float(spec["stiffness"]) * scale
        self.k3 = float(spec.get("cubic", 0.0)) * scale
        self.c = float(spec.get("damping", 0.0))
        self.kt = float(spec.get("transverse_stiffness", 1e6))
        self.plate_r = float(spec.get("plate", {}).get("radius", 0.035))
        self.plate_hw = float(spec.get("plate", {}).get("half_width", 0.06))

    def forward(self, frames: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        _, m = frames
        n = m[self.link] @ self.axis.to(m)
        return n / n.norm()

    def deflection(self, x: torch.Tensor, frames=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Compression along the forward axis (m) and the offset across it."""
        frames = frames if frames is not None else self.rig.frames(x)
        rest = self.rig.point(frames, self.link, self.point)
        n = self.forward(frames)
        d = x[self.node] - rest
        delta = -(d * n).sum()
        return delta, d + delta * n

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        delta, across = self.deflection(x)
        prev, _ = self.deflection(ctx.x_prev.to(x.dtype))
        e = 0.5 * self.k * delta.square() + 0.25 * self.k3 * delta.clamp_min(0).pow(4)
        e = e + 0.5 * self.kt * across.square().sum()
        return e + 0.5 * self.c / ctx.h * (delta - prev.detach()).square()


class Belts:
    """Webbing paths through anchors and body points, one tension per path; the payout of a
    load-limited path is auxiliary state."""

    name = "dummy_belts"

    def __init__(self, paths: dict[str, dict[str, Any]], point: Callable) -> None:
        self.paths = paths  # name -> {points: [...], k, limit, rest}
        self.point = point  # (x, frames, spec) -> (3,) tensor

    def length(self, name: str, x: torch.Tensor, frames=None) -> torch.Tensor:
        pts = torch.stack([self.point(x, frames, p) for p in self.paths[name]["points"]])
        return (pts[1:] - pts[:-1]).norm(dim=-1).sum()

    def _payout(self, name: str, ctx: StepContext, x: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(ctx.aux.get(f"belt_payout/{name}", 0.0), dtype=x.dtype).to(x.device)

    def stretch(self, name: str, x: torch.Tensor, ctx: StepContext, frames=None) -> torch.Tensor:
        rest = self.paths[name]["rest"]
        return self.length(name, x, frames) - rest - self._payout(name, ctx, x)

    def tension(self, name: str, x: torch.Tensor, ctx: StepContext, frames=None) -> torch.Tensor:
        p = self.paths[name]
        e = self.stretch(name, x, ctx, frames).clamp_min(0)
        return (p["k"] * e).clamp_max(p["limit"])

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        frames = None
        out = x.new_zeros(())
        for name, p in self.paths.items():
            e = self.stretch(name, x, ctx, frames).clamp_min(0)
            k, f = p["k"], p["limit"]
            yield_e = f / k
            elastic = 0.5 * k * e.clamp_max(yield_e).square()
            plastic = f * (e - yield_e).clamp_min(0)
            out = out + elastic + plastic
        return out

    def aux_state(self) -> dict[str, AuxSpec]:
        return {f"belt_payout/{n}": AuxSpec() for n in self.paths}

    def aux_initial(self) -> dict[str, torch.Tensor]:
        return {f"belt_payout/{n}": torch.zeros((), dtype=F64) for n in self.paths}

    def advance(self, aux, x, ctx: StepContext, inputs) -> dict[str, torch.Tensor]:
        from frontier_nedo.energy import positions

        x = positions(x, ctx)
        out = {}
        for name, p in self.paths.items():
            key = f"belt_payout/{name}"
            paid = torch.as_tensor(aux.get(key, 0.0), dtype=x.dtype).to(x.device)
            e = self.length(name, x) - p["rest"] - paid
            out[key] = (paid + (e - p["limit"] / p["k"]).clamp_min(0)).to(F64)
        return out


class Grip:
    """Hands held to rim points by a spring whose force levels off at ``max_force``."""

    name = "dummy_grip"

    def __init__(self, items: list[tuple[int, torch.Tensor, torch.Tensor, float, float]], rig):
        self.items, self.rig = items, rig  # (link, local point, target, k, max force)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        frames = self.rig.frames(x)
        e = x.new_zeros(())
        for link, local, target, k, fmax in self.items:
            d = (self.rig.point(frames, link, local) - target.to(x)).norm()
            e = e + fmax**2 / k * (torch.sqrt(1.0 + (k * d / fmax) ** 2) - 1.0)
        return e


class Capsules:
    """The dummy's collision capsules and spheres in world coordinates."""

    def __init__(self, rig: Rig, items: list[dict[str, Any]], chest: Chest | None) -> None:
        self.rig, self.chest = rig, chest
        self.link = torch.tensor([it["link"] for it in items], dtype=torch.long)
        self.a = torch.tensor(np.asarray([it["a"] for it in items]), dtype=F64)
        self.b = torch.tensor(np.asarray([it["b"] for it in items]), dtype=F64)
        self.r = torch.tensor([it["r"] for it in items], dtype=F64)

    def ends(self, x: torch.Tensor, frames=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o, m = frames if frames is not None else self.rig.frames(x)
        a = o[self.link] + (m[self.link] @ self.a.to(x)[..., None])[..., 0]
        b = o[self.link] + (m[self.link] @ self.b.to(x)[..., None])[..., 0]
        r = self.r.to(x)
        if self.chest is not None:  # the sternum plate moves with the sternum node
            lateral = m[self.chest.link] @ self.chest.lateral.to(m)
            lateral = lateral / lateral.norm() * self.chest.plate_hw
            c = x[self.chest.node]
            a = torch.cat((a, (c - lateral)[None]))
            b = torch.cat((b, (c + lateral)[None]))
            r = torch.cat((r, r.new_tensor([self.chest.plate_r])))
        return a, b, r


def capsule_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(P, C) distance of points to capsule axes."""
    ab = b - a
    ap = p[:, None, :] - a[None]
    t = ((ap * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-30)[None]).clamp(0, 1)
    return (ap - t[..., None] * ab[None]).norm(dim=-1)


class CushionDummyContact:
    """Cubic penalty between cushion vertices and the dummy's collision surfaces."""

    name = "cushion_dummy_contact"

    def __init__(self, vertices: torch.Tensor, capsules: Capsules, *, radius: float, k: float):
        self.v, self.caps, self.rc, self.k = vertices, capsules, radius, k

    def distances(self, x: torch.Tensor) -> torch.Tensor:
        a, b, r = self.caps.ends(x)
        return capsule_distance(x[self.v], a, b) - r[None]

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return self.k * (self.rc - self.distances(x)).clamp_min(0).pow(3).sum()


class DummyObstacles:
    """Spring-and-damper penalty of the dummy's capsules against seat, floor and wheel.
    Each capsule is sampled at points along its axis."""

    name = "dummy_obstacles"

    def __init__(self, rig: Rig, groups: list[dict[str, Any]], samples: int = 5) -> None:
        self.rig, self.groups = rig, groups
        t = torch.linspace(0.0, 1.0, samples, dtype=F64)
        for g in groups:
            g["t"] = t

    def depths(self, x: torch.Tensor, ctx: StepContext, g: dict[str, Any], frames=None):
        a, b, r = g["caps"].ends(x, frames)
        t = g["t"].to(x)
        pts = a[:, None] + t[None, :, None] * (b - a)[:, None]
        d = g["obstacle"].sdf(pts.reshape(-1, 3), ctx).reshape(pts.shape[:2]) - r[:, None]
        return (-d).clamp_min(0)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        frames = self.rig.frames(x)
        prev_frames = self.rig.frames(ctx.x_prev.to(x.dtype))
        e = x.new_zeros(())
        for g in self.groups:
            pen = self.depths(x, ctx, g, frames)
            prev = self.depths(ctx.x_prev.to(x.dtype), ctx, g, prev_frames).detach()
            e = e + 0.5 * g["k"] * pen.square().sum()
            e = e + 0.5 * g["c"] / ctx.h * (pen - prev).square().sum()
        return e


class BoxLinkContact:
    """Cubic penalty between cushion vertices and boxes carried by links (the cover flaps):
    a vertex is taken into the link's rest coordinates and measured against the rest box."""

    name = "cover_contact"

    def __init__(
        self,
        rig: Rig,
        vertices: torch.Tensor,
        boxes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
        *,
        radius: float,
        k: float,
    ) -> None:
        self.rig, self.v, self.rc, self.k = rig, vertices, radius, k
        self.link = [b[0] for b in boxes]
        self.centre = [torch.tensor(b[1], dtype=F64) for b in boxes]
        self.rot = [torch.tensor(b[2], dtype=F64) for b in boxes]
        self.half = [torch.tensor(b[3], dtype=F64) for b in boxes]

    def distances(self, x: torch.Tensor) -> list[torch.Tensor]:
        if not self.link:
            return []
        o, m = self.rig.frames(x)
        p = x[self.v]
        out = []
        for i, c, r, h in zip(self.link, self.centre, self.rot, self.half, strict=True):
            rest = torch.linalg.solve(m[i], (p - o[i]).T).T  # the vertices at the link's rest
            local = (rest - c.to(x)) @ r.to(x)
            d = local.abs() - h.to(x)
            out.append(safe_norm(d.clamp_min(0)) + d.max(-1).values.clamp_max(0))
        return out

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        e = x.new_zeros(())
        for d in self.distances(x):
            e = e + self.k * (self.rc - d).clamp_min(0).pow(3).sum()
        return e


class TearSeam:
    """A tear seam between two links: at each seam point a spring joins the point carried by
    one link to the same point carried by the other. Its force over the opening ``d`` is
    ``27/4 F u (1 - u)^2`` with ``u = d / release``: it rises to the tear force ``F`` at a
    third of ``release``, falls to zero force and zero stiffness at ``release`` and stays
    zero (the seam is torn). Force and stiffness are continuous, and no history is needed,
    so every solver sees the same seam."""

    name = "tear_seam"

    def __init__(
        self,
        rig: Rig,
        points: list[tuple[int, int, np.ndarray]],
        *,
        tear_force: float,
        release: float,
    ) -> None:
        self.rig = rig
        self.a = [p[0] for p in points]
        self.b = [p[1] for p in points]
        self.p = torch.tensor(np.asarray([p[2] for p in points]), dtype=F64)
        self.f, self.release = tear_force, release

    def openings(self, x: torch.Tensor) -> torch.Tensor:
        """Squared openings (m^2) of the seam points."""
        frames = self.rig.frames(x)
        gaps = [
            self.rig.point(frames, a, p) - self.rig.point(frames, b, p)
            for a, b, p in zip(self.a, self.b, self.p, strict=True)
        ]
        return torch.stack(gaps).square().sum(-1)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        sq = self.openings(x)
        u = ((sq + 1e-24).sqrt() / self.release).clamp_max(1.0)
        u2 = torch.where(u < 1.0, sq / self.release**2, torch.ones_like(u))
        e = u2 / 2.0 - 2.0 * u2 * u / 3.0 + u2 * u2 / 4.0
        return (6.75 * self.f * self.release * e).sum()

    def force(self, x: torch.Tensor) -> float:
        """Largest seam force (N); zero once every point is torn."""
        u = (self.openings(x.detach().double()).sqrt() / self.release).clamp(0.0, 1.0)
        return float((6.75 * self.f * u * (1.0 - u).square()).max())


class PackHold:
    """The folded pack keeps its shape until the inflator fires: each cushion vertex is held
    at its stowed position by a spring scaled by the control ``pack_hold`` (1 before ignition,
    0 from 1 ms after). It stands for the fold's own cohesion, which a membrane cannot carry;
    without it the crash pulse folds the gathered panels through each other."""

    name = "pack_hold"

    def __init__(self, vertices: torch.Tensor, stowed: torch.Tensor, stiffness: float) -> None:
        self.v, self.p, self.k = vertices, stowed.double(), stiffness

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        scale = float(ctx.controls.get("pack_hold", 0.0))  # type: ignore[arg-type]
        if scale <= 0.0:
            return x.new_zeros(())
        d = x[self.v] - self.p.to(x)
        return 0.5 * scale * self.k * d.square().sum()


def stow(
    local: np.ndarray, rear: np.ndarray, radius: float, pack: float, depth: float
) -> np.ndarray:
    """The cushion gathered into the module's can: both panels shrunk in their plane to
    radius ``pack`` and stretched along the axis to ``depth`` (the front panel's centre).
    The fabric is compressed everywhere, which tension-only fibres carry at no energy."""
    c = pack / radius
    rho = np.hypot(local[:, 0], local[:, 1]) / radius
    out = local.copy()
    out[:, :2] *= c
    out[:, 2] = np.where(rear, 0.5 * depth * rho, depth * (1.0 - 0.5 * rho))
    return out


def hinge_of(joints: list[Joint], link: Link) -> Joint:
    """The joint whose child is ``link``."""
    for j in joints:
        if j.child == link.name:
            return j
    raise ValueError(f"no joint carries {link.name}")


class CoverOpening:
    """The prescribed cover opening of ``start: cover_open``: each flap turns about its hinge
    from closed at ``fire_time`` to its open angle (``open``, within the hinge's upper limit)
    ``cover_time`` later, along a smoothstep in time. ``shift``: the module's offset from the
    scene (the seat track)."""

    def __init__(
        self,
        hinges: list[Joint],
        shift: np.ndarray,
        open_angle: float,
        fire_time: float,
        cover_time: float,
    ) -> None:
        self.hinges, self.shift, self.open = hinges, np.asarray(shift, float), open_angle
        self.fire_time, self.cover_time = fire_time, max(cover_time, 1e-9)

    def angle(self, hinge: Joint) -> float:
        return min(self.open, hinge.upper) if hinge.upper is not None else self.open

    def fraction(self, t: Any) -> Any:
        """Opened fraction at time ``t`` (a float, or a tensor in a traced step)."""
        u = (t - self.fire_time) / self.cover_time
        u = u.clamp(0.0, 1.0) if isinstance(u, torch.Tensor) else min(max(u, 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)

    def pose(self, hinge: Joint, angle: float) -> np.ndarray:
        """(4, 4) world transform of the flap turned by ``angle`` about its hinge."""
        n = np.asarray(hinge.axis, float) / np.linalg.norm(hinge.axis)
        k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
        r = np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
        o = np.asarray(hinge.origin, float) + self.shift
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = r, o - r @ o
        return out

    def at(self, hinge: Joint, t: float) -> np.ndarray:
        return self.pose(hinge, self.fraction(t) * self.angle(hinge))


@dataclass
class Prologue:
    """What is drawn of the cushion before its solve starts (``start: cover_open``): the
    pack in the can (``pack``, hidden behind the closed cover), moving to the solved
    positions as the cover opens. Only the drawing uses it."""

    rows: slice
    pack: np.ndarray
    opening: CoverOpening

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        f = self.opening.fraction(t)
        if f >= 1.0:
            return x
        out = np.array(x, dtype=np.float64, copy=True)
        out[self.rows] = self.pack + f * (out[self.rows] - self.pack)
        return out.astype(np.asarray(x).dtype)


def moved(link: Link, shift: np.ndarray) -> Link:
    """A copy of ``link`` translated by ``shift`` (the steering wheel with the seat track)."""
    if not np.any(shift):
        return link
    pose = link.pose.copy()
    pose[:3, 3] += shift
    return replace(
        link,
        com=link.com + shift,
        pose=pose,
        collision=[Shape(c.kind, c.points + shift, c.triangles) for c in link.collision],
        visual=[Shape(v.kind, v.points + shift, v.triangles) for v in link.visual],
    )


def fit_box(shape: Shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre, axes (columns) and half extents of a tessellated box."""
    p = np.asarray(shape.points, np.float64)
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    rot = vt.T
    if np.linalg.det(rot) < 0:
        rot[:, 2] *= -1
    local = (p - c) @ rot
    return c, rot, np.abs(local).max(0)


# -- building --------------------------------------------------------------------------------------


def shipped(relative: str) -> Path:
    with as_file(files(__name__.rpartition(".")[0]) / relative) as path:
        return Path(path)


def _read(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


def load_occupant(occupant: str = "") -> tuple[Scene, dict[str, Any], dict[str, Any]]:
    """The scene (:func:`frontier_nedo.scene.load`), the airbag setup (steering wheel, belts,
    hands, padded surfaces: ``<scene>.airbag.yaml``) and the occupant's data
    (``occupant.yaml``: chest, landmarks, joint additions, looks).

    ``occupant``: empty for the shipped seat and dummy; a URDF, MJCF or USD articulation to
    seat in the shipped seat instead (its ``joints.yaml`` and ``occupant.yaml`` read from
    beside it when present); or a scene file with its ``<stem>.airbag.yaml`` beside it."""
    shipped_setup = shipped(DEFAULT_SETUP)
    path = Path(occupant) if occupant else shipped_setup
    if path.suffix.lower() in ARTICULATED:
        setup = _read(shipped_setup)
        seat = shipped_setup.parent / setup["scene"]
        raw = _read(seat)
        for b in raw.get("bodies", []):  # the seat's meshes, wherever the scene is written
            if "mesh" in b:
                b["mesh"] = str((seat.parent / b["mesh"]).resolve())
        for entry in raw.get("articulated", [])[1:]:  # the airbag module
            for key in ("source", "joints"):
                if key in entry:
                    entry[key] = str((seat.parent / entry[key]).resolve())
        entry = raw["articulated"][0]
        entry["source"] = str(path.resolve())
        joints = path.with_name("joints.yaml")
        if joints.exists():
            entry["joints"] = str(joints.resolve())
        else:
            entry.pop("joints", None)
        data = path.with_name("occupant.yaml")
        setup["occupant_data"] = str(data.resolve()) if data.exists() else None
        with tempfile.TemporaryDirectory() as tmp:
            scene_file = Path(tmp) / "scene.yaml"
            scene_file.write_text(yaml.safe_dump(raw, sort_keys=False))
            scene = load(scene_file)
        base = shipped_setup.parent
    else:
        if not path.name.endswith(".airbag.yaml"):
            path = path.with_name(f"{path.stem}.airbag.yaml")
        if not path.exists():
            raise FileNotFoundError(f"{path}: the airbag setup of the scene is missing")
        setup = _read(path)
        base = path.parent
        scene = load(base / setup["scene"])
    ref = setup.get("occupant_data")
    data = _read(base / ref) if ref else {}
    return scene, setup, data


def _local(name: str) -> str:
    """A link's name without its assembly prefix (``dummy/head`` -> ``head``)."""
    return name.split("/", 1)[-1]


def build_dummy(s: DummySetup, device: torch.device | str = "cpu") -> Problem:
    """The airbag/dummy problem of one :class:`DummySetup`."""
    dev = torch.device(device)
    world, ext, side = load_occupant(s.occupant)
    steer = ext["steering"]
    track = torch.tensor([-s.seat_track, 0.0, 0.0], dtype=F64)  # the wheel, relative to the seat
    occupant_assembly = world.links[0].assembly if world.links else ""
    if s.start not in STARTS:
        raise ValueError(f"unknown start {s.start!r} ({', '.join(STARTS)})")
    module = steer.get("module")
    if s.start != "folded" and module is None:
        raise ValueError(f"start: {s.start} needs steering.module in the airbag setup")
    cover_open = s.start == "cover_open"
    placed = [
        b if b.assembly == occupant_assembly else moved(b, track.numpy())
        for b in world.links
        if b.mass > 0
    ]
    # cover_open: the cover's flaps move by prescription, outside the solve
    flaps = [b for b in placed if cover_open and b.assembly != occupant_assembly and not b.fixed]
    links = [b for b in placed if b not in flaps]
    vehicle = [b for b in world.bodies if b.role == "obstacle"]
    is_occupant = [b.assembly == occupant_assembly for b in links]

    # -- cushion on the hub ------------------------------------------------------------------------
    axes = frame(float(steer["column_angle_deg"]))
    hub = torch.tensor(steer["hub"], dtype=F64) + track
    radius = s.cushion_radius
    gap = s.gap if s.gap > 0 else (0.10 if s.start == "stowed" else 0.04)
    local, tris, rear, column = cushion_mesh(radius, s.cells, gap)
    stowed_local = None
    if module is not None:
        pack = min(float(module["half_height"]), float(module["half_width"])) - 0.012
        stowed_local = stow(local, rear, radius, pack, float(module["depth"]) - 0.012)
    if s.start == "stowed":
        assert stowed_local is not None
        start_local = stowed_local
    else:
        start_local = accordion_fold(
            local,
            column,
            s.cells,
            compression=s.fold_compression,
            pleat_columns=s.pleat_columns,
            strip_columns=max(1, math.ceil(RETAINER_RADIUS / (2 * radius / s.cells))),
        )
    # the cushion's base: the retainer plate (the can's floor, recessed behind the hub when
    # the module says so), or the cover's plane for cover_open
    plate_at = hub + axes[2] * float((module or {}).get("retainer", 0.0))
    base = hub if s.start == "folded" else plate_at
    if cover_open:
        assert module is not None
        base = plate_at + axes[2] * (float(module["depth"]) + MOUTH_CLEARANCE)
    rest_pts = base + torch.as_tensor(local) @ axes
    start_pts = base + torch.as_tensor(start_local) @ axes
    rho = np.hypot(local[:, 0], local[:, 1])
    retainer = torch.as_tensor(rear & (rho < RETAINER_RADIUS + 1e-9))

    # -- links as octahedra ------------------------------------------------------------------------
    names = [_local(b.name) for b in links]
    pose = {_local(b.name): b.pose for b in links}

    def to_rest(link: str, point: Any) -> np.ndarray:
        t = pose[link]
        return t[:3, :3] @ np.asarray(point, float) + t[:3, 3]

    def dir_rest(link: str, vec: Any) -> np.ndarray:
        return pose[link][:3, :3] @ np.asarray(vec, float)

    node_pos, link_axes, link_half = [], [], []
    scene_bodies = [
        Body(
            "cushion",
            rest_pts,
            triangles=torch.as_tensor(tris),
            pinned=retainer,
            density=s.fabric_density,
            thickness=3e-4,
        )
    ]
    for name, b in zip(names, links, strict=True):
        nodes, ax, hf = link_frame(b)
        node_pos.append(nodes)
        link_axes.append(ax)
        link_half.append(hf)
        scene_bodies.append(Body(name, nodes, pinned=torch.full((6,), bool(b.fixed))))
    chest_spec = side.get("chest")
    if chest_spec is not None:
        cl = chest_spec["link"]
        chest_spec = dict(chest_spec) | {
            "point": to_rest(cl, chest_spec["point"]).tolist(),
            "axis": dir_rest(cl, chest_spec.get("axis", (1, 0, 0))).tolist(),
            "lateral": dir_rest(cl, chest_spec.get("lateral", (0, 1, 0))).tolist(),
        }
        scene_bodies.append(Body("sternum", torch.tensor([chest_spec["point"]], dtype=F64)))
    scene = Scene_(scene_bodies).to(dev, torch.float32)
    off = scene.offsets
    cushion_n = scene_bodies[0].vertex_count
    node_idx = torch.tensor([[off[1 + i] + k for k in range(6)] for i in range(len(links))])
    sternum = off[-1] if chest_spec is not None else -1
    mass = scene.mass.clone()
    for i, b in enumerate(links):
        mass[node_idx[i]] = b.mass / 6.0
    if chest_spec is not None:
        mass[sternum] = float(chest_spec.get("mass", 0.45))
    scene.mass = mass
    rig = Rig(
        names,
        node_idx,
        torch.stack(link_axes),
        torch.stack(link_half),
        torch.tensor(np.asarray([b.com for b in links]), dtype=F64),
        torch.tensor([b.mass for b in links], dtype=F64),
    )
    rest64 = scene.rest.double().cpu()
    for i in range(len(links)):
        rest64[node_idx[i]] = node_pos[i]
    freq = float(side.get("rigid", {}).get("frequency_hz", 400.0))
    module_hz = float((module or {}).get("rigid_hz", freq))
    hz = [freq if occ else module_hz for occ in is_occupant]
    rigid = jt.RigidFrames(
        node_idx,
        rest64,
        torch.tensor(
            [b.mass / 6.0 * (2 * math.pi * f) ** 2 for b, f in zip(links, hz, strict=True)],
            dtype=F64,
        ),
    )
    edges: list[tuple[int, int]] = [
        (int(node_idx[i, a]), int(node_idx[i, c]))
        for i in range(len(links))
        for a, c in jt.FRAME_PAIRS.tolist()
    ]

    # -- joints: frontier_nedo.joints, plus the occupant's stiffening -----------------------------
    jdefaults = side.get("joint_defaults", {})
    frames = {
        b.name: (node_idx[i], torch.from_numpy(np.asarray(b.com, np.float64)), link_axes[i],
                 link_half[i])
        for i, b in enumerate(links)
    }  # fmt: skip
    ties, joints = articulation(
        world.joints,
        frames,
        rest64,
        float(jdefaults.get("position_stiffness", 5e6)),
        float(jdefaults.get("limit_stiffness", 2e3)),
    )
    extra_joints = side.get("joints", {})
    stiff_coords, k_ext, k_cubic = [], [], []
    for c in joints.joints:
        prm = extra_joints.get(_local(c.name), {})
        if prm:
            stiff_coords.append(c)
            k_ext.append(float(prm.get("extension_stiffness", c.stiffness)))
            k_cubic.append(float(prm.get("cubic", 0.0)))
    stiffening = JointStiffening(stiff_coords, k_ext, k_cubic)
    for j in world.joints:
        if j.parent in frames and j.child in frames:
            pa, ch = names.index(_local(j.parent)), names.index(_local(j.child))
            edges += [(int(a), int(b)) for a in node_idx[pa] for b in node_idx[ch]]

    # -- chest, capsules, belts, grip --------------------------------------------------------------
    chest = None
    if chest_spec is not None:
        chest = Chest(rig, chest_spec, sternum, s.chest_stiffness_scale)
        edges += [(sternum, int(a)) for a in node_idx[chest.link]]
    cap_items = []
    for i, b in enumerate(links):
        if not is_occupant[i]:
            continue
        for c in b.collision:
            a_, b_, r_ = fit_capsule(c)
            cap_items.append({"link": i, "a": a_, "b": b_, "r": r_})

    landmarks = {
        k: {"link": v["link"], "point": to_rest(v["link"], v["point"]).tolist()}
        for k, v in side.get("landmarks", {}).items()
    }

    def landmark_point(x: torch.Tensor, frames, p: dict[str, Any]) -> torch.Tensor:
        if "anchor" in p:
            return torch.as_tensor(p["anchor"], dtype=x.dtype, device=x.device)
        name = p["landmark"]
        frames = frames if frames is not None else rig.frames(x)
        if name == "chest" and chest is not None:
            return x[chest.node] + chest.plate_r * chest.forward(frames)
        if name not in landmarks:
            raise KeyError(f"belt path: no landmark {name!r} in the occupant's data")
        lm = landmarks[name]
        return rig.point(frames, rig.index(lm["link"]), torch.tensor(lm["point"], dtype=F64))

    belt_paths = {}
    for name, b in ext.get("belts", {}).items():
        limit = float(b.get("load_limit", 1e9))
        belt_paths[name] = {
            "points": b["path"],
            "k": float(b["stiffness"]),
            "limit": s.belt_load_limit if name == "shoulder" else limit,
            "preload": float(b.get("preload", 0.0)),
            "rest": 0.0,
        }
    belts = Belts(belt_paths, landmark_point)
    grip_items = []
    for hand, g in ext.get("grip", {}).items():
        if hand not in landmarks:
            continue
        lm = landmarks[hand]
        target = torch.tensor(g["point"], dtype=F64) + track
        grip_items.append(
            (
                rig.index(lm["link"]),
                torch.tensor(lm["point"], dtype=F64),
                target,
                float(g.get("stiffness", 5e3)),
                float(g.get("max_force", 150.0)),
            )
        )
    grip = Grip(grip_items, rig)

    # -- vehicle obstacles -------------------------------------------------------------------------
    # the retainer plate behind the cushion, as wide as the module's can when there is one
    plate = [0.075, 0.075, 0.03]
    if module is not None:
        plate = [float(module["half_height"]) + 0.004, float(module["half_width"]) + 0.004, 0.03]
    hub_box = Obstacle(
        "hub",
        "box",
        {
            "center": ((hub if s.start == "folded" else plate_at) - axes[2] * 0.038).to(
                dev, torch.float32
            ),
            "half": torch.tensor(plate, device=dev),
            "rotation": axes.T.contiguous().to(dev, torch.float32),
        },
    )
    # the head's clearance is measured to a plate on the hub, wherever the retainer sits
    hub_face = Obstacle(
        "hub_face",
        "box",
        {
            "center": (hub - axes[2] * 0.038).to(dev, torch.float32),
            "half": torch.tensor(plate, device=dev),
            "rotation": axes.T.contiguous().to(dev, torch.float32),
        },
    )
    rim_r = float(steer.get("rim_radius", 0.19))
    rim_c = hub - axes[2] * 0.03
    wheel = [hub_box]
    for k in range(10):
        a0, a1 = 2 * math.pi * k / 10, 2 * math.pi * (k + 1) / 10
        pa = rim_c + rim_r * (math.cos(a0) * axes[0] + math.sin(a0) * axes[1])
        pb = rim_c + rim_r * (math.cos(a1) * axes[0] + math.sin(a1) * axes[1])
        wheel.append(
            Obstacle(
                f"rim{k}",
                "capsule",
                {
                    "a": pa.to(dev, torch.float32),
                    "b": pb.to(dev, torch.float32),
                    "radius": 0.014,
                },
            )
        )
    # cover_open: a plate in the can's mouth holds the cushion's rear panel (the pack behind
    # it fills the can), and the flaps stand at their open angle
    opening = CoverOpening(
        [hinge_of(world.joints, b) for b in flaps],
        track.numpy(),
        math.radians(s.open_angle_deg),
        s.fire_time,
        s.cover_time,
    )
    if cover_open:
        assert module is not None
        wheel.append(
            Obstacle(
                "throat",
                "box",
                {
                    "center": (base - axes[2] * 0.018).to(dev, torch.float32),
                    "half": torch.tensor(
                        [float(module["half_height"]), float(module["half_width"]), 0.01],
                        device=dev,
                    ),
                    "rotation": axes.T.contiguous().to(dev, torch.float32),
                },
            )
        )
        for b, hinge in zip(flaps, opening.hinges, strict=True):
            pose = opening.pose(hinge, opening.angle(hinge))
            for k, c in enumerate(b.collision):
                p = c.points @ pose[:3, :3].T + pose[:3, 3]
                centre, rot, half = fit_box(Shape(c.kind, p, c.triangles))
                wheel.append(
                    Obstacle(
                        f"{_local(b.name)}{k}",
                        "box",
                        {
                            "center": torch.tensor(centre, dtype=torch.float32, device=dev),
                            "half": torch.tensor(half, dtype=torch.float32, device=dev),
                            "rotation": torch.tensor(rot, dtype=torch.float32, device=dev),
                        },
                    )
                )
    # the module's fixed walls (the can) hold the stowed cushion; its moving parts (the cover
    # flaps) are pushed open by it
    flap_boxes = []
    for i, b in enumerate(links):
        if is_occupant[i]:
            continue
        for k, c in enumerate(b.collision):
            centre, rot, half = fit_box(c)
            if b.fixed:
                wheel.append(
                    Obstacle(
                        f"{names[i]}{k}",
                        "box",
                        {
                            "center": torch.tensor(centre, dtype=torch.float32, device=dev),
                            "half": torch.tensor(half, dtype=torch.float32, device=dev),
                            "rotation": torch.tensor(rot, dtype=torch.float32, device=dev),
                        },
                    )
                )
            else:
                flap_boxes.append((i, centre, rot, half))
    groups = []

    def link_caps(allowed: tuple[str, ...]) -> Capsules:
        items = [it for it in cap_items if names[it["link"]] in allowed]
        return Capsules(rig, items, None)

    pads = ext.get("obstacles", {})
    for b in vehicle:
        pad = pads.get(b.name, {})
        touching = tuple(pad.get("links", ()))
        if b.shape is None or b.shape.get("kind") != "box" or not touching:
            continue
        ob = Obstacle(
            b.name,
            "box",
            {
                "center": torch.tensor(b.shape["center"], dtype=torch.float32, device=dev),
                "half": torch.tensor(b.shape["half"], dtype=torch.float32, device=dev),
                "rotation": torch.tensor(
                    b.shape.get("rotation", np.eye(3)), dtype=torch.float32, device=dev
                ),
            },
        )
        groups.append(
            {
                "obstacle": ob,
                "caps": link_caps(touching),
                "k": float(pad.get("stiffness", 2e4)),
                "c": float(pad.get("damping", 300.0)),
            }
        )
    for ob in wheel:
        groups.append({"obstacle": ob, "caps": link_caps(WHEEL_LINKS), "k": 1e6, "c": 500.0})
    dummy_obstacles = DummyObstacles(rig, [g for g in groups if g["caps"].link.numel()])

    # -- scene-wide terms --------------------------------------------------------------------------
    body_id = scene.body_id
    cushion_tri = scene.triangles[body_id[scene.triangles[:, 0]] == 0]
    mu_m, lam_m = stable_lame(s.fabric_et, FABRIC_POISSON, membrane=True)
    x0 = scene.rest.clone()
    x0[:cushion_n] = start_pts.to(dev, torch.float32)
    surface = cushion_tri.unique()
    free_surface = surface[~scene.pinned[surface]]
    accel, _ = pulse(s.delta_v, s.peak_g)
    gas = InflatorVentGas(
        cushion_tri,
        initial_volume=float(enclosed_volume(x0.double(), cushion_tri)),
        initial_pressure=P_AMBIENT,
        inflator_mass=s.inflator_mass,
        fill_time=s.fill_time,
        fire_time=s.fire_time,
        vent_area=2 * math.pi * (0.5 * s.vent_diameter) ** 2,
        gas_temperature=s.gas_temperature,
        dt=s.dt,
    )
    obstacle_contact = ObstacleContact(
        wheel, free_surface, radius=CONTACT_RADIUS, stiffness=CONTACT_STIFFNESS,
        friction=s.friction,
    )  # fmt: skip
    pair = PairContact(
        scene,
        radius=CONTACT_RADIUS,
        query_radius=CONTACT_QUERY,
        stiffness=CONTACT_STIFFNESS,
        friction=s.friction,
        rest_exclusion=STOWED_EXCLUSION if s.start == "stowed" else 0.014,
    )
    contact_spec = side.get("contact", {})
    # links left out of cushion contact (``contact.cushion_exclude``): the shipped dummy's
    # forearms, which the one-direction folded pack, wider than a real module, overlaps on
    # the rim before it inflates
    skip = set(contact_spec.get("cushion_exclude", ()))
    cushion_caps = Capsules(rig, [it for it in cap_items if names[it["link"]] not in skip], chest)
    cushion_dummy = CushionDummyContact(
        free_surface,
        cushion_caps,
        radius=float(contact_spec.get("radius", CONTACT_RADIUS)),
        k=float(contact_spec.get("stiffness", CONTACT_STIFFNESS)),
    )
    flap_contact = (
        BoxLinkContact(rig, free_surface, flap_boxes, radius=CONTACT_RADIUS, k=CONTACT_STIFFNESS)
        if flap_boxes
        else None
    )
    seam_spec = (module or {}).get("seam")
    seam = None
    if seam_spec is not None and all(n in names for n in seam_spec["links"]):
        la, lb = (names.index(n) for n in seam_spec["links"])
        seam = TearSeam(
            rig,
            [(la, lb, np.asarray(p, float) + track.numpy()) for p in seam_spec["points"]],
            tear_force=float(seam_spec["tear_force"]),
            release=float(seam_spec["release"]),
        )
        edges += [(int(a), int(b)) for a in node_idx[la] for b in node_idx[lb]]
    dummy_terms: list[Any] = [rigid, *([ties] if ties is not None else []), joints]
    dummy_terms += [stiffening, dummy_obstacles, grip]
    if chest is not None:
        dummy_terms.append(chest)
    if seam is not None:
        dummy_terms.append(seam)

    # -- settle the dummy in the seat under gravity, then pretension the belts ---------------------
    dummy_rows = torch.cat(
        [node_idx[i] for i in range(len(links)) if is_occupant[i]]
        + ([torch.tensor([sternum])] if chest_spec is not None else [])
    )
    settled = settle(x0.double(), dummy_rows, dummy_terms, scene.mass.double())
    x0[dummy_rows] = settled[dummy_rows].float()
    for name, p in belt_paths.items():
        length = float(belts.length(name, settled))
        p["rest"] = length - p["preload"] / p["k"]

    membrane = MembraneNeoHookean(scene, cushion_tri, mu_m, lam_m)
    if s.start == "stowed":
        # woven fabric: fibres carry tension only, so the cushion gathered into the can stores
        # no energy in its compressed fibres (they buckle below the mesh's scale)
        fabric: Any = FabricAnisotropic(
            membrane,
            0.0,
            0.5 * math.pi,
            k_fibre=s.fabric_et,
            k_compress=1e-4 * s.fabric_et,
            k_shear=0.02 * s.fabric_et,
            lock_angle=0.6,
            k_lock=0.2 * s.fabric_et,
            transition=s.fibre_transition,
        )
    else:
        fabric = membrane
    if s.start == "stowed":
        # 2 kN/m per vertex: the 35 g pulse on a vertex's fabric moves it under 1 mm
        hold = PackHold(free_surface, x0[free_surface].double(), 2.0e3)
        terms_pack: list[Any] = [hold]
    else:
        terms_pack = []
    terms: list[Any] = [
        *terms_pack,
        fabric,
        HingeBending(scene, cushion_tri, 1e-5),
        gas,
        FrameAcceleration(scene, (1.0, 0.0, 0.0), control="crash_accel"),
        obstacle_contact,
        pair,
        cushion_dummy,
        *([flap_contact] if flap_contact is not None else []),
        *dummy_terms,
        belts,
        AirbagReport(
            scene,
            tissue_tets=scene.tets,
            membrane_triangles=cushion_tri,
            membrane_stiffness=s.fabric_et,
            contacts=[pair],
            obstacle_contacts=[obstacle_contact],
        ),
    ]
    undirected = torch.tensor(edges, dtype=torch.long, device=dev).sort(dim=1).values.unique(dim=0)
    extra = torch.cat((undirected.T, undirected.T.flip(0)), dim=1)
    scene.graph_edges = torch.cat((scene.graph_edges, extra), dim=1)

    def controls(t: float) -> dict[str, Any]:
        out: dict[str, Any] = {"crash_accel": accel(t)}
        if s.start == "stowed":
            out["pack_hold"] = min(max((s.fire_time + 1e-3 - t) / 1e-3, 0.0), 1.0)
        return out

    wide = SignalPrecision()
    signals = dummy_signals(
        rig, landmarks, [t for t in (ties, joints, stiffening) if t is not None], joints,
        stiffening, chest, belts, cushion_dummy, dummy_obstacles, gas,
        hub_face, int(np.flatnonzero(~rear)[0]), hub, axes, x0, wide,
    )  # fmt: skip
    if "head" in names:
        on_rim = rim_force(dummy_obstacles, names.index("head"), wide)
        signals["head_rim_force_n"] = on_rim
        # 1.0 while the head is on the steering rim (spring force above RIM_CONTACT_N)
        signals["head_rim_contact"] = lambda x, ctx: (on_rim(x, ctx) > RIM_CONTACT_N).to(F64)
    hinges = [c for c in joints.joints if c.name.split("/")[0] != occupant_assembly]
    if opening.hinges:

        def cover_prescribed(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            angle = torch.as_tensor(opening.fraction(ctx.t) * opening.open, dtype=F64)
            return angle * (180.0 / math.pi)

        signals["cover_opening_deg"] = cover_prescribed
    elif hinges:

        def cover_opening(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            xd = x.detach().to(wide(x))
            c = StepContext(xd, torch.zeros_like(xd), xd, ctx.h, ctx.t, ctx.controls)
            q = torch.stack([torch.as_tensor(h.coordinate(xd, c)).reshape(()) for h in hinges])
            return q.max() * (180.0 / math.pi)

        signals["cover_opening_deg"] = cover_opening
    setup = asdict(s) | {"hub_distance": float(steer.get("hub_distance", 0.0)) + s.seat_track}
    problem = DummyProblem(
        "airbag",
        scene,
        terms,
        dt=s.dt,
        steps=s.steps,
        controls=controls,
        initial_positions=x0,
        initial_velocity=torch.zeros_like(x0),
        obstacles=wheel,
        signal_fns={**signals},
        meta={
            "domain": "airbag",
            "units": "SI",
            "setup": setup,
            "reference": "newton",
            "occupant": "seated occupant dummy (generic 50th-percentile male)"
            if not s.occupant
            else s.occupant,
            "occupant_mass_kg": float(rig.mass[torch.tensor(is_occupant)].sum())
            + (float(chest_spec.get("mass", 0.0)) if chest_spec else 0.0),
            "contact_radius_m": CONTACT_RADIUS,
        },
    )
    wide.problem = problem
    problem.newton_inner = ReusedTangent()
    problem.rig = rig  # type: ignore[attr-defined]
    looks = side.get("looks", {}) | (module or {}).get("looks", {})
    parts = visual_parts(links, vehicle, rig, track, looks, pads)
    for b, hinge in zip(flaps, opening.hinges, strict=True):
        names_ = looks.get(_local(b.name), [])
        for k, v in enumerate(b.visual):
            look = names_[k] if k < len(names_) else "cover"
            parts.parts.append(
                VisualPart(
                    f"{_local(b.name)}/{k}_{look}",
                    look,
                    v.points,
                    v.triangles,
                    None,
                    motion=partial(opening.at, hinge),
                )
            )
    problem.visual_parts = parts  # type: ignore[attr-defined]
    if cover_open and stowed_local is not None:
        # drawn while the cover opens: the cushion moves from its pack in the can (behind the
        # closed cover) to the solved positions as the flaps open
        pack_pts = (plate_at + torch.as_tensor(stowed_local) @ axes).numpy()
        problem.prologue = Prologue(slice(0, cushion_n), pack_pts, opening)  # type: ignore[attr-defined]
    # the same meshes as frontier_nedo.scene visual maps (rollouts and the live viewer)
    problem.visuals = visual_maps(parts, rig, links)  # type: ignore[attr-defined]
    return problem


def rim_force(
    obstacles: DummyObstacles, link: int, wide: SignalPrecision
) -> Callable[[torch.Tensor, StepContext], torch.Tensor]:
    """Signal: the spring force (N) of the steering rim's segments on ``link``'s capsules,
    summed over the contact samples (the damping is left out). The capsules of ``link`` are
    found once, here, so the export traces a fixed gather."""
    groups = []
    for g in obstacles.groups:
        if g["obstacle"].name.startswith("rim"):
            rows = torch.nonzero(g["caps"].link == link).flatten()
            if rows.numel():
                groups.append((g, rows))

    def force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        xd = x.detach().to(wide(x))
        frames = obstacles.rig.frames(xd)
        total = xd.new_zeros(())
        for g, rows in groups:
            pen = obstacles.depths(xd, ctx, g, frames)[rows.to(xd.device)]
            total = total + g["k"] * pen.sum()
        return total

    return force


def settle(
    x: torch.Tensor,
    rows: torch.Tensor,
    terms: list[Any],
    mass: torch.Tensor,
    *,
    outer: int = 40,
    tolerance: float = 1e-6,
) -> torch.Tensor:
    """Static equilibrium of the dummy under gravity (float64 Newton, the rest fixed).

    Runs on the CPU whatever the problem's device: a dense float64 Hessian of a few hundred
    unknowns is fast there and slow on GPUs with little float64 throughput. The result is
    returned on ``x``'s device."""
    device = x.device
    x = x.detach().to("cpu", F64).clone()
    rows = rows.cpu()
    g = torch.tensor([0.0, 0.0, -9.81], dtype=F64)
    mrow = mass.detach().to("cpu", F64)[rows]

    def energy(sub: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        full = x.clone()
        full[rows] = sub.reshape(-1, 3)
        ctx = StepContext(prev, torch.zeros_like(prev), prev, 1.0, 0.0, {})
        e = -(mrow[:, None] * g * sub.reshape(-1, 3)).sum()
        for t in terms:
            e = e + t.energy(full, ctx)
        return e

    sub = x[rows].reshape(-1).clone()
    for _ in range(outer):
        prev = x.clone()
        prev[rows] = sub.reshape(-1, 3)
        prev = prev.detach()
        with torch.enable_grad():
            s_ = sub.clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(energy(s_, prev), s_)
        if float(grad.norm()) < tolerance:
            break
        hess = torch.autograd.functional.hessian(
            lambda v, p=prev: energy(v, p), sub, vectorize=True
        )
        assert isinstance(hess, torch.Tensor)
        hess = 0.5 * (hess + hess.T)
        shift = 0.0
        while True:
            try:
                eye = torch.eye(hess.shape[0], dtype=F64)
                step = torch.linalg.solve(hess + shift * eye, -grad)
                break
            except RuntimeError:
                shift = max(1.0, 10 * shift)
        e0 = float(energy(sub, prev))
        alpha = 1.0
        while alpha > 1e-6 and float(energy(sub + alpha * step, prev)) > e0:
            alpha *= 0.5
        sub = (sub + alpha * step).detach()
    x[rows] = sub.reshape(-1, 3)
    return x.to(device)


# -- signals ---------------------------------------------------------------------------------------


class SignalPrecision:
    """The dtype the dummy's signals compute in: float64, or the state's own dtype while
    the problem is exported. The joint angles in the signals go through ``atan``, which ONNX
    Runtime implements for float32 only, so the exported signals are float32."""

    def __init__(self) -> None:
        self.problem: Problem | None = None

    def __call__(self, x: torch.Tensor) -> torch.dtype:
        exporting = bool(getattr(self.problem, "_export", False))
        return x.dtype if exporting else F64


def dummy_signals(
    rig: Rig,
    landmarks: dict[str, Any],
    joint_terms: list[Any],
    joints: jt.JointTerms,
    stiffening: JointStiffening,
    chest: Chest | None,
    belts: Belts,
    contact: CushionDummyContact,
    obstacles: DummyObstacles,
    gas: InflatorVentGas,
    hub_box: Obstacle,
    front_centre: int,
    hub: torch.Tensor,
    axes: torch.Tensor,
    start: torch.Tensor,
    wide: SignalPrecision,
) -> dict[str, Callable[[torch.Tensor, StepContext], torch.Tensor]]:
    """Signal functions of the dummy scene. Each returns a 0-d tensor computed with tensor
    operations only, so the export can trace them into its finish graph; ``start``: the
    initial positions (absolute), the reference of the head excursion; ``wide``: the dtype
    they compute in."""
    names = rig.names
    head = names.index("head") if "head" in names else None
    pelvis = names.index("pelvis") if "pelvis" in names else None
    neck_j = next((c for c in joints.joints if _local(c.name) == "neck_upper"), None)
    gvec = torch.tensor([0.0, 0.0, -G], dtype=F64)

    def net_force(x: torch.Tensor, ctx: StepContext, link: int, include) -> torch.Tensor:
        """Resultant force (N) on a link from contact, joints and belts, without inertia and
        the crash pseudo-force: m times the link's acceleration in an inertial frame minus
        gravity."""
        with torch.enable_grad():
            xr = x.detach().to(wide(x)).requires_grad_(True)
            c = StepContext(
                xr.detach(), torch.zeros_like(xr), xr.detach(), ctx.h, ctx.t, ctx.controls,
                aux=ctx.aux,
            )  # fmt: skip
            e = xr.new_zeros(())
            for term in include:
                e = e + term.energy(xr, c)
            (g,) = torch.autograd.grad(e, xr)
        return -g[rig.nodes[link]].sum(0)

    def accel_g(link: int, include) -> Callable[[torch.Tensor, StepContext], torch.Tensor]:
        m = float(rig.mass[link])

        def fn(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            force = net_force(x, ctx, link, include)
            f = force + m * gvec.to(force)
            return f.norm() / m / G

        return fn

    contact_terms = [contact, obstacles, *joint_terms, belts]

    def crash_accel_g(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        a = ctx.controls.get("crash_accel", 0.0)
        return torch.as_tensor(a, dtype=F64, device=x.device) / G  # type: ignore[arg-type]

    out: dict[str, Callable[[torch.Tensor, StepContext], torch.Tensor]] = {
        "pressure_kpa": lambda x, ctx: (gas.pressure(x, ctx, at_start=True) - gas.p_amb) / 1e3,
        "volume_l": lambda x, ctx: 1e3 * gas.volume(x.detach()),
        "gas_mass_g": lambda x, ctx: 1e3 * gas.step_q(ctx)[0] / gas.rt,
        "deploy_depth_mm": lambda x, ctx: (
            1e3 * ((x[front_centre].detach() - hub.to(x)) * axes[2].to(x)).sum()
        ),
        "crash_accel_g": crash_accel_g,
    }
    for name, p in belts.paths.items():
        del p
        out[f"{name}_belt_force_n"] = lambda x, ctx, n=name: torch.as_tensor(
            belts.tension(n, x.detach().to(wide(x)), ctx)
        )
    if chest is not None:
        out["chest_deflection_mm"] = lambda x, ctx: (
            1e3 * chest.deflection(x.detach().to(wide(x)))[0]
        )
    torso = [names.index(n) for n in ("thorax", "abdomen") if n in names]
    if torso:

        def torso_force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            with torch.enable_grad():
                xr = x.detach().to(wide(x)).requires_grad_(True)
                (g,) = torch.autograd.grad(contact.energy(xr, ctx), xr)
            nodes = torch.cat([rig.nodes[i] for i in torso])
            if chest is not None:
                nodes = torch.cat((nodes, torch.tensor([chest.node])))
            return g[nodes].sum(0).norm()

        out["torso_force_n"] = torso_force
    if head is not None:
        out["head_accel_g"] = accel_g(head, contact_terms)
        out["head_force_n"] = lambda x, ctx: net_force(x, ctx, head, [contact]).norm()
        cg = landmarks.get("head_cg", {"link": "head", "point": [0.0, 0.0, 0.0]})
        cg_local = torch.tensor(cg["point"], dtype=F64)
        # the head's centre of gravity in the initial (settled) state; a constant, so the
        # export traces the excursion as a difference against it
        start_x = float(rig.point(rig.frames(start.detach().double()), head, cg_local)[0])

        def excursion(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            xd = x.detach().to(wide(x))
            p = rig.point(rig.frames(xd), head, cg_local.to(xd))
            return 1e3 * (p[0] - start_x)

        out["head_excursion_mm"] = excursion

        def hub_clear(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            xd = x.detach().to(wide(x))
            p = rig.point(rig.frames(xd), head, cg_local.to(xd))
            return 1e3 * hub_box.sdf(p[None].float(), ctx).min() - 85.0

        out["head_hub_clearance_mm"] = hub_clear
    if pelvis is not None:
        out["pelvis_accel_g"] = accel_g(pelvis, contact_terms)
    if neck_j is not None and head is not None:

        def neck(x: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
            """Axial force (tension positive) and flexion moment of the upper neck joint on
            the head, without damping."""
            force_on_head = net_force(x, ctx, head, joint_terms)
            xd = x.detach().to(wide(x))
            up = rig.frames(xd)[1][head][:, 2]
            up = up / up.norm()
            c = StepContext(xd, torch.zeros_like(xd), xd, ctx.h, ctx.t, ctx.controls)
            q = neck_j.coordinate(xd, c)
            if neck_j in stiffening.coords:
                moment = stiffening.moment(stiffening.coords.index(neck_j), q)
            else:
                moment = neck_j.stiffness * (q - neck_j.rest)
            return -(force_on_head * up).sum(), torch.as_tensor(moment)

        out["neck_axial_force_n"] = lambda x, ctx: neck(x, ctx)[0]
        out["neck_flexion_moment_nm"] = lambda x, ctx: neck(x, ctx)[1]
    return out


def hic(
    times: np.ndarray, accel_g: np.ndarray, window: float = 0.015
) -> tuple[float, float, float]:
    """Head injury criterion over windows up to ``window`` s: (HIC, t1, t2)."""
    t = np.asarray(times, float)
    a = np.asarray(accel_g, float)
    v = np.concatenate(([0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))))
    best = (0.0, 0.0, 0.0)
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            dt = t[j] - t[i]
            if dt > window + 1e-12:
                break
            mean = (v[j] - v[i]) / dt
            if mean <= 0:
                continue
            value = dt * mean**2.5
            if value > best[0]:
                best = (value, t[i], t[j])
    return best


def injury_summary(times: list[float], signals: list[dict[str, float]]) -> dict[str, float]:
    """Peaks and criteria of a run: head g, HIC15, chest deflection, neck, belt, pelvis, and
    whether the head reached the steering rim (``head_rim_contact``)."""

    def series(key: str) -> np.ndarray:
        return np.asarray([s.get(key, math.nan) for s in signals], float)

    t = np.asarray(times, float)
    out: dict[str, float] = {}
    if "head_accel_g" in signals[-1]:
        a = series("head_accel_g")
        out["head_peak_g"] = float(np.nanmax(a))
        out["hic15"], t1, t2 = hic(t, np.nan_to_num(a))
        out["hic15_t1_ms"], out["hic15_t2_ms"] = 1e3 * t1, 1e3 * t2
        f = series("head_force_n")
        touching = np.flatnonzero(f > 50.0)
        out["head_cushion_contact_ms"] = float(1e3 * t[touching[0]]) if touching.size else math.nan
    if "head_rim_force_n" in signals[-1]:
        rim = np.nan_to_num(series("head_rim_force_n"))
        out["head_rim_peak_n"] = float(rim.max())
        # 1.0 when the head reached the steering rim
        out["head_rim_contact"] = float(rim.max() > RIM_CONTACT_N)
        hit = np.flatnonzero(rim > RIM_CONTACT_N)
        out["head_rim_contact_ms"] = float(1e3 * t[hit[0]]) if hit.size else math.nan
    for key, name in (
        ("chest_deflection_mm", "chest_deflection_peak_mm"),
        ("pelvis_accel_g", "pelvis_peak_g"),
        ("shoulder_belt_force_n", "shoulder_belt_peak_n"),
        ("lap_belt_force_n", "lap_belt_peak_n"),
        ("neck_flexion_moment_nm", "neck_flexion_peak_nm"),
        ("pressure_kpa", "peak_pressure_kpa"),
        ("head_excursion_mm", "head_excursion_peak_mm"),
    ):
        if key in signals[-1]:
            out[name] = float(np.nanmax(series(key)))
    if "neck_axial_force_n" in signals[-1]:
        n = series("neck_axial_force_n")
        out["neck_tension_peak_n"] = float(np.nanmax(n))
        out["neck_compression_peak_n"] = float(-np.nanmin(n))
    return out


# -- drawing ---------------------------------------------------------------------------------------


@dataclass
class VisualPart:
    """A drawn mesh moving rigidly with ``link`` (fixed in the vehicle frame when None);
    ``points`` at rest, world coordinates."""

    name: str
    material: str
    points: np.ndarray
    triangles: np.ndarray
    link: int | None
    # prescribed world transform (4, 4) at time t, for parts moved outside the solve
    motion: Callable[[float], np.ndarray] | None = None


class VisualParts:
    """The occupant's and the vehicle's visual meshes and their pose per state."""

    def __init__(self, parts: list[VisualPart], rig: Rig) -> None:
        self.parts, self.rig = parts, rig

    def poses(self, x: torch.Tensor, t: float | None = None) -> np.ndarray:
        """(K, 4, 4) world transform of every part at unknowns ``x`` (positions) and time
        ``t`` (prescribed parts; at rest without it). A link's linear map is orthonormalised
        (polar factor), so the drawn mesh stays rigid."""
        o, m = self.rig.frames(x.detach().double().cpu())
        u, _, vh = torch.linalg.svd(m)
        r = u @ vh
        out = np.tile(np.eye(4), (len(self.parts), 1, 1))
        for k, p in enumerate(self.parts):
            if p.motion is not None:
                if t is not None:
                    out[k] = p.motion(t)
                continue
            if p.link is None:
                continue
            out[k, :3, :3] = r[p.link].numpy()
            out[k, :3, 3] = o[p.link].numpy()
        return out


class ReusedTangent:
    """Inner solve of the Newton reference (``problem.newton_inner``): conjugate gradients
    on exact Hessian-vector products, preconditioned by a factorised tangent that is kept
    across iterations and time steps and assembled again only when CG needs more than
    ``max_cg`` iterations. The step still converges on the exact gradient (Newton keeps its
    line search); only the cost of assembling the dense tangent is saved."""

    def __init__(self, max_cg: int = 30, rtol: float = 1e-4) -> None:
        self.max_cg, self.rtol = max_cg, rtol
        self.factor: Any = None
        self.stale = True
        self.assemblies = 0

    def _refresh(self, system: Any) -> None:
        import scipy.linalg as sla

        h = system.matrix()
        h = np.asarray(h.toarray() if hasattr(h, "toarray") else h, float)
        shift = 0.0
        scale = float(np.abs(np.diag(h)).max())
        while True:
            try:
                self.factor = sla.cho_factor(h + shift * np.eye(h.shape[0]))
                break
            except np.linalg.LinAlgError:
                shift = max(1e-8 * scale, 10.0 * shift)
        self.stale = False
        self.assemblies += 1

    def __call__(self, system: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        import scipy.linalg as sla

        refreshed = self.stale or self.factor is None
        if refreshed:
            self._refresh(system)
        b = system.rhs.double().numpy()
        x = np.zeros_like(b)
        r = b.copy()
        z = sla.cho_solve(self.factor, r)
        p = z.copy()
        rz = float(r @ z)
        target = self.rtol * float(np.linalg.norm(b))
        k = 0
        for k in range(1, self.max_cg + 1):
            hp = system.hvp(torch.from_numpy(p)).numpy()
            curv = float(p @ hp)
            if curv <= 0.0:
                if k == 1:
                    x = z  # the preconditioned gradient still descends
                break
            a = rz / curv
            x += a * p
            r -= a * hp
            if float(np.linalg.norm(r)) <= target:
                break
            z = sla.cho_solve(self.factor, r)
            rz, rz_old = float(r @ z), rz
            p = z + (rz / rz_old) * p
        if k >= self.max_cg or float(np.linalg.norm(r)) > target:
            self.stale = True  # assemble again at the next iteration
        return torch.from_numpy(x), {"cg_iterations": k, "tangent_assembled": refreshed}


def visual_parts(
    links: list[Link],
    vehicle: list[Any],
    rig: Rig,
    track: torch.Tensor,
    looks: dict[str, list[str]],
    pads: dict[str, Any],
) -> VisualParts:
    """Every link's visual meshes (they move with the link) and the vehicle's (fixed; the
    steering rim follows ``seat_track``), at rest in world coordinates. ``looks``: the look
    of each visual mesh of a link, in order; ``pads``: the look of each vehicle body."""
    parts: list[VisualPart] = []
    for i, b in enumerate(links):
        name = _local(b.name)
        names = looks.get(name, [])
        for k, v in enumerate(b.visual):
            look = names[k] if k < len(names) else "dummy_vinyl"
            parts.append(VisualPart(f"{name}/{k}_{look}", look, v.points, v.triangles, i))
    for b in vehicle:
        shift = track.numpy() if b.name.startswith("steering") else np.zeros(3)
        look = pads.get(b.name, {}).get("look", "painted")
        if len(b.points) and len(b.triangles):
            parts.append(VisualPart(b.name, look, b.points + shift, b.triangles, None))
    return VisualParts(parts, rig)


# twin material of each look (frontier_train.learned_solver.materials.MATERIALS)
TWIN_MATERIALS = {
    "dummy_vinyl": "painted",
    "dummy_jacket": "fabric",
    "steel": "metal",
    "hardware": "metal",
    "rubber": "rubber",
    "target_yellow": "painted",
    "target_black": "plastic",
    "seat_foam": "fabric",
    "carpet": "fabric",
    "black_plastic": "plastic",
    "cover": "plastic",
    "painted": "painted",
}


def visual_maps(parts: VisualParts, rig: Rig, links: list[Link]) -> list[VisualMap]:
    """The visual parts as :class:`frontier_nedo.scene.build.VisualMap`: points carried by
    their link's frame vertices (weights from :func:`frontier_nedo.joints.frame_weights`).
    Parts fixed in the vehicle ride on a fixed link's frame; without one they are left out."""
    fixed = next((i for i, b in enumerate(links) if b.fixed), None)
    out: list[VisualMap] = []
    for p in parts.parts:
        if p.motion is not None:
            out.append(PrescribedVisual.of(p))
            continue
        i = p.link if p.link is not None else fixed
        if i is None:
            continue
        pts = torch.from_numpy(np.asarray(p.points, np.float64))
        w = jt.frame_weights(pts, rig.com[i], rig.axes[i], rig.half[i]).numpy()
        index = np.broadcast_to(rig.nodes[i].numpy(), w.shape).copy()
        out.append(VisualMap(p.name, index, w, None, np.asarray(p.triangles, np.int64)))
    return out


@dataclass
class PrescribedVisual(VisualMap):
    """A visual mesh moved by prescription, not by scene vertices: ``apply(x, t)`` places
    ``points`` (at rest, world) by ``motion(t)``. ``timed`` tells a viewer to pass the time."""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    motion: Callable[[float], np.ndarray] | None = None
    timed: bool = True

    @classmethod
    def of(cls, part: VisualPart) -> PrescribedVisual:
        n = len(part.points)
        return cls(
            part.name,
            np.zeros((n, 1), np.int64),
            np.zeros((n, 1)),
            None,
            np.asarray(part.triangles, np.int64),
            points=np.asarray(part.points, np.float64),
            motion=part.motion,
        )

    def apply(self, x: np.ndarray, t: float | None = None) -> np.ndarray:  # type: ignore[override]
        if self.motion is None or t is None:
            return self.points.copy()
        m = self.motion(t)
        return self.points @ m[:3, :3].T + m[:3, 3]


class DummyProblem(Problem):
    """The airbag/dummy problem: its geometry names a material per visual part, and it
    measures a residual by how far it would move the vertices (:meth:`free_flight`)."""

    def free_flight(self, gradient: torch.Tensor, h: float | None = None) -> torch.Tensor:
        """Per vertex, the distance the residual ``gradient`` would move it in one step if
        only its inertia resisted: ``h^2 |g_i| / m_i`` (m), zero on pinned vertices.

        The cushion has almost no bending stiffness, so most of its motion over a deployment
        is free flight, and implicit Euler does not damp an error there: a substep left
        ``e`` from its minimiser gives every later substep a velocity error ``e / h``. The
        largest value over the cushion bounds what one substep adds; the norm of the whole
        gradient does not, because the occupant's links carry most of it."""
        h = self.dt if h is None else h
        mass = self.scene.mass.to(device=gradient.device, dtype=torch.float64)
        free = self.free.to(gradient.device)
        length = gradient.detach().double().norm(dim=-1)
        return (h * h * length / mass.clamp_min(1e-30)).masked_fill(~free, 0.0)

    def gradient(self, x: torch.Tensor, step: Step) -> torch.Tensor:
        g = super().gradient(x, step)
        if not x.requires_grad and not self._export:  # what last_free_flight() reads
            self.__dict__["_seen"] = (g.detach(), step.h)
        return g

    def last_free_flight(self) -> torch.Tensor | None:
        """:meth:`free_flight` of the gradient evaluated last: after a solved step, of the
        residual the step ended with. None before any gradient."""
        seen = self.__dict__.get("_seen")
        return None if seen is None else self.free_flight(*seen)

    def geometry(self):  # type: ignore[override]
        geo = super().geometry()
        parts = self.__dict__.get("visual_parts")
        if parts is not None:
            table = {p.name: TWIN_MATERIALS.get(p.material, "plastic") for p in parts.parts}
            geo.scene["materials"] = {"cushion": "fabric", **table}
        return geo


# -- registration ----------------------------------------------------------------------------------


def _common(params: dict[str, Any], gen: torch.Generator) -> dict[str, Any]:
    return {
        "cushion_radius": pick(params, "cushion_radius", gen, 0.30, 0.36),
        "fabric_et": pick(params, "fabric_et", gen, 2e4, 8e4, log=True),
        "fabric_density": pick(params, "fabric_density", gen, 0.17, 0.25),
        "inflator_mass": pick(params, "inflator_mass", gen, 0.035, 0.065),
        "fill_time": pick(params, "fill_time", gen, 0.02, 0.04),
        "gas_temperature": pick(params, "gas_temperature", gen, 450.0, 750.0),
        "vent_diameter": pick(params, "vent_diameter", gen, 0.02, 0.045),
        "friction": pick(params, "friction", gen, 0.2, 0.6),
        "fold_compression": pick(params, "fold_compression", gen, 0.5, 0.75),
        "pleat_columns": round(pick(params, "pleat_columns", gen, 0.5, 2.5)),
        "delta_v": pick(params, "delta_v", gen, 13.0, 16.5),
        "peak_g": pick(params, "peak_g", gen, 28.0, 42.0),
        "fire_time": pick(params, "fire_time", gen, 0.010, 0.025),
        "seat_track": pick(params, "seat_track", gen, -0.03, 0.03),
        "belt_load_limit": pick(params, "belt_load_limit", gen, 3.5e3, 5.5e3),
        "chest_stiffness_scale": pick(params, "chest_stiffness_scale", gen, 0.8, 1.25),
    }


def dummy_problem(params: dict[str, Any], gen: torch.Generator) -> Problem:
    values = _common(params, gen)
    for k in ("cells", "dt", "gap", "occupant", "start", "cover_time", "steps"):
        if k in params:
            values[k] = type(getattr(DummySetup, k))(params[k])
    n = int(params.get("substeps", 1))
    if n < 1:
        raise ValueError(f"substeps must be 1 or more, got {n}")
    macro_dt = float(values.get("dt", DummySetup.dt))
    steps = int(values.get("steps", DummySetup.steps))
    values |= {"dt": macro_dt / n, "steps": steps * n}
    problem = build_dummy(DummySetup(**values), device_of(params))
    problem.substeps = n  # type: ignore[attr-defined]
    problem.macro_dt = macro_dt  # type: ignore[attr-defined]
    return problem


PROBLEMS.register(
    "dummy",
    "A driver airbag and a belted, seated occupant dummy (generic 50th-percentile male) in a "
    "frontal crash; the cover's opening motion is prescribed and the cushion is solved from "
    "ignition; the occupant's motion follows from inertia, belt, seat and bag",
)(dummy_problem)

__all__ = [
    "DummySetup",
    "VisualPart",
    "VisualParts",
    "build_dummy",
    "hic",
    "injury_summary",
    "load_occupant",
    "settle",
]
