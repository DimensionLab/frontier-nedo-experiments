# SPDX-License-Identifier: Apache-2.0
"""Generate the shipped seated occupant dummy (generic 50th-percentile male) and the driver
seat scene: ``src/frontier_nedo_airbag/assets/``.

Run once when the dummy changes; the outputs are committed and nothing here runs at runtime:

    uv run --no-project --python 3.12 --with trimesh --with manifold3d --with numpy \
        --with scipy --with usd-core --with pyyaml --with shapely --with mapbox-earcut \
        python packages/frontier-nedo-airbag/scripts/make_dummy_assets.py

Outputs
    ``assets/dummy/dummy.urdf``        links, inertials, revolute joints with limits,
                                       visual meshes and collision capsules/spheres
    ``assets/dummy/meshes/*.obj``      one high-resolution visual mesh per link and material
    ``assets/dummy/joints.yaml``       joint stiffness and damping (scene format sidecar)
    ``assets/dummy/occupant.yaml``     airbag extension: nonlinear neck, chest, landmarks
    ``assets/dummy/dummy.usdc``
                                       the same articulation in OpenUSD (UsdPhysics)
    ``assets/driver_seat.yaml`` and ``assets/seat/*.obj``
                                       seat, floor, steering wheel, belt anchors, the seated
                                       posture of the occupant

Geometry is our own: tapered capsules and ellipsoids sized from public anthropometry (see
``assets/dummy/README.md``), joined with Manifold booleans and smoothed with trimesh. Links
are defined standing (x forward, y left, z up, metres); the URDF's zero pose is the seated
driving posture (the seated angles are baked into the joint origins), and the scene file
tilts the pelvis and places it at the H-point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
import yaml
from trimesh.creation import cylinder, icosphere

ROOT = Path(__file__).resolve().parents[1] / "src" / "frontier_nedo_airbag" / "assets"
DUMMY = ROOT / "dummy"
SEAT = ROOT / "seat"

BODY_MASS = 78.0  # kg
STATURE = 1.75  # m
# de Leva (1996), adjusted Zatsiorsky-Seluyanov parameters, male: mass fraction and radii
# of gyration (sagittal x, transverse y, longitudinal z) as fractions of segment length
DE_LEVA = {
    "head_neck": (0.0694, (0.362, 0.376, 0.312)),
    "upper_trunk": (0.1596, (0.716, 0.454, 0.659)),
    "middle_trunk": (0.1633, (0.482, 0.383, 0.468)),
    "lower_trunk": (0.1117, (0.615, 0.551, 0.587)),
    "upper_arm": (0.0271, (0.285, 0.269, 0.158)),
    "forearm": (0.0162, (0.276, 0.265, 0.121)),
    "hand": (0.0061, (0.628, 0.513, 0.401)),
    "thigh": (0.1416, (0.329, 0.329, 0.149)),
    "shank": (0.0433, (0.255, 0.249, 0.103)),
    "foot": (0.0137, (0.257, 0.245, 0.124)),
}
HEAD_MASS = 4.5  # kg, head alone; the rest of de Leva's head+neck goes to the neck link
STERNUM_MASS = 0.45  # kg, taken out of the thorax (Lobdell et al. 1973 sternal mass)


def frac(name: str) -> float:
    return DE_LEVA[name][0]


def gyration(name: str) -> tuple[float, float, float]:
    return DE_LEVA[name][1]


# -- mesh helpers (trimesh primitives, Manifold booleans, trimesh smoothing) -------------------


def ellipsoid(radii, centre, subdivisions: int = 4) -> trimesh.Trimesh:
    m = icosphere(subdivisions=subdivisions, radius=1.0)
    m.apply_scale(radii)
    m.apply_translation(centre)
    return m


def tapered(a, b, ra: float, rb: float, subdivisions: int = 4) -> trimesh.Trimesh:
    """A tapered capsule: the convex hull of two spheres."""
    s0 = icosphere(subdivisions=subdivisions, radius=ra)
    s0.apply_translation(a)
    s1 = icosphere(subdivisions=subdivisions, radius=rb)
    s1.apply_translation(b)
    return trimesh.convex.convex_hull(np.vstack((s0.vertices, s1.vertices)))


def disc(radius: float, height: float, centre, axis, sections: int = 96) -> trimesh.Trimesh:
    m = cylinder(radius=radius, height=height, sections=sections)
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
    m.apply_translation(centre)
    return m


def union(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return trimesh.boolean.union(meshes, engine="manifold")


def finish(m: trimesh.Trimesh, target_faces: int = 24_000, smooth: int = 8) -> trimesh.Trimesh:
    """Remesh finer (loop subdivision) until about ``target_faces``, then Taubin smoothing."""
    m = m.copy()
    m.merge_vertices()
    while len(m.faces) * 4 <= target_faces:
        m = m.subdivide_loop(1)
    if smooth:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=smooth)
    m.fix_normals()
    return m


def target(centre, normal, radius: float = 0.022) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """A calibration target: a thin disc in quadrants, (yellow, black) meshes."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    base = disc(radius, 0.0015, (0, 0, 0), (0, 0, 1), sections=128)
    quads = []
    for k in range(4):
        a0, a1 = k * math.pi / 2, (k + 1) * math.pi / 2
        left_of_a0 = np.array([-math.sin(a0), math.cos(a0), 0.0])
        right_of_a1 = np.array([math.sin(a1), -math.cos(a1), 0.0])
        q = base.slice_plane([0, 0, 0], left_of_a0, cap=True)
        quads.append(q.slice_plane([0, 0, 0], right_of_a1, cap=True))
    yellow = trimesh.util.concatenate([quads[0], quads[2]])
    black = trimesh.util.concatenate([quads[1], quads[3]])
    rot = trimesh.geometry.align_vectors([0, 0, 1], normal)
    out = []
    for m in (yellow, black):
        m.apply_transform(rot)
        m.apply_translation(np.asarray(centre) + 0.0008 * normal)
        out.append(m)
    return out[0], out[1]


# -- the dummy ---------------------------------------------------------------------------------


@dataclass
class Link:
    name: str
    parent: str | None
    origin: tuple[float, float, float]  # joint origin in the parent link frame (standing)
    mass: float
    com: tuple[float, float, float]
    length: float  # segment length for the radii of gyration
    gyr: tuple[float, float, float]
    collision: list[dict]
    limits: tuple[float, float] = (0.0, 0.0)
    parts: dict[str, trimesh.Trimesh] = field(default_factory=dict)

    @property
    def inertia(self) -> tuple[float, float, float]:
        return tuple(self.mass * (g * self.length) ** 2 for g in self.gyr)  # type: ignore[return-value]


def capsule(a, b, r: float) -> dict:
    return {"type": "capsule", "a": [float(v) for v in a], "b": [float(v) for v in b], "r": r}


def sphere(c, r: float) -> dict:
    return {"type": "sphere", "c": [float(v) for v in c], "r": r}


def build_links() -> list[Link]:
    m = BODY_MASS
    side = {"l": 1.0, "r": -1.0}
    hn = frac("head_neck") * m
    links = [
        Link(
            "pelvis",
            None,
            (0, 0, 0),
            frac("lower_trunk") * m,
            (-0.03, 0, 0.04),
            0.1457,
            gyration("lower_trunk"),
            [capsule((-0.035, -0.085, 0.03), (-0.035, 0.085, 0.03), 0.105)],
        ),
        Link(
            "abdomen",
            "pelvis",
            (-0.03, 0, 0.12),
            frac("middle_trunk") * m,
            (0.0, 0, 0.09),
            0.2155,
            gyration("middle_trunk"),
            [capsule((-0.01, -0.07, 0.09), (-0.01, 0.07, 0.09), 0.10)],
            (-0.5, 0.5),
        ),
        Link(
            "thorax",
            "abdomen",
            (0.0, 0, 0.18),
            frac("upper_trunk") * m - STERNUM_MASS,
            (-0.02, 0, 0.14),
            0.30,
            gyration("upper_trunk"),
            [
                capsule((-0.03, 0.065, 0.04), (-0.03, 0.065, 0.22), 0.10),
                capsule((-0.03, -0.065, 0.04), (-0.03, -0.065, 0.22), 0.10),
                capsule((-0.03, -0.12, 0.26), (-0.03, 0.12, 0.26), 0.07),
            ],
            (-0.5, 0.5),
        ),
        Link(
            "neck",
            "thorax",
            (-0.03, 0, 0.32),
            hn - HEAD_MASS,
            (0.0, 0, 0.05),
            0.10,
            (0.3, 0.3, 0.2),
            [capsule((0, 0, 0.01), (0, 0, 0.09), 0.045)],
            (-0.8, 1.0),
        ),
        Link(
            "head",
            "neck",
            (0.0, 0, 0.10),
            HEAD_MASS,
            (0.02, 0, 0.07),
            0.2033,
            gyration("head_neck"),
            [capsule((0.02, 0, 0.035), (0.02, 0, 0.11), 0.085)],
            (-0.6, 0.6),
        ),
    ]
    for s, sg in side.items():
        links += [
            Link(
                f"upper_arm_{s}",
                "thorax",
                (-0.03, sg * 0.19, 0.26),
                frac("upper_arm") * m,
                (0, 0, -0.12),
                0.2817,
                gyration("upper_arm"),
                [capsule((0, 0, -0.03), (0, 0, -0.25), 0.045)],
                (-3.0, 0.8),
            ),
            Link(
                f"lower_arm_{s}",
                f"upper_arm_{s}",
                (0, 0, -0.28),
                (frac("forearm") + frac("hand")) * m,
                (0, 0, -0.16),
                0.36,
                gyration("forearm"),
                [capsule((0, 0, -0.01), (0, 0, -0.25), 0.04), sphere((0, 0, -0.33), 0.045)],
                (-2.5, 0.0),
            ),
            Link(
                f"thigh_{s}",
                "pelvis",
                (0, sg * 0.085, 0),
                frac("thigh") * m,
                (0, 0, -0.18),
                0.4222,
                gyration("thigh"),
                [capsule((0, 0, -0.03), (0, 0, -0.38), 0.075)],
                (-2.2, 0.5),
            ),
            Link(
                f"shin_{s}",
                f"thigh_{s}",
                (0, 0, -0.42),
                (frac("shank") + frac("foot")) * m,
                (0.02, 0, -0.25),
                0.434,
                gyration("shank"),
                [
                    capsule((0, 0, -0.02), (0, 0, -0.36), 0.05),
                    # the foot, fixed at 30 degrees of plantar flexion for the seated posture
                    capsule((-0.03, 0, -0.43), (0.03 + 0.17, 0, -0.43 - 0.098), 0.04),
                ],
                (0.0, 2.4),
            ),
        ]
    return links


def visuals(link: Link) -> dict[str, trimesh.Trimesh]:
    """Visual parts of one link by material: skin, jacket, hardware, target_yellow/black."""
    n = link.name
    parts: dict[str, list[trimesh.Trimesh]] = {}

    def add(mat: str, m: trimesh.Trimesh) -> None:
        parts.setdefault(mat, []).append(m)

    def targets(c, nrm, r=0.022) -> None:
        y, b = target(c, nrm, r)
        add("target_yellow", y)
        add("target_black", b)

    sg = 1.0 if n.endswith("_l") else -1.0
    if n == "head":
        skull = union(
            [
                ellipsoid((0.098, 0.08, 0.108), (0.02, 0, 0.09), 5),
                ellipsoid((0.072, 0.062, 0.062), (0.05, 0, 0.03), 5),
                ellipsoid((0.016, 0.013, 0.024), (0.112, 0, 0.065), 4),
                ellipsoid((0.012, 0.01, 0.006), (0.098, 0, 0.004), 3),
                disc(0.026, 0.012, (0.015, 0.079, 0.075), (0, 1, 0)),
                disc(0.026, 0.012, (0.015, -0.079, 0.075), (0, 1, 0)),
            ]
        )
        add("skin", finish(skull, 40_000))
        for s in (1, -1):
            targets((0.02, s * 0.0855, 0.10), (0, s, 0), 0.028)
        targets((0.03, 0, 0.197), (0.25, 0, 1), 0.02)
    elif n == "neck":
        stack = []
        z = 0.004
        for k in range(5):
            stack.append(disc(0.047, 0.012, (0, 0, z + 0.006), (0, 0, 1)))
            z += 0.012
            if k < 4:
                stack.append(disc(0.05, 0.005, (0, 0, z + 0.0025), (0, 0, 1)))
                z += 0.005
        add("rubber", trimesh.util.concatenate([s for i, s in enumerate(stack) if i % 2 == 0]))
        add("hardware", trimesh.util.concatenate([s for i, s in enumerate(stack) if i % 2]))
        add("hardware", disc(0.03, 0.02, (0, 0, 0.095), (0, 0, 1)))
    elif n == "thorax":
        jacket = union(
            [
                tapered((-0.03, 0.065, 0.03), (-0.03, 0.07, 0.22), 0.105, 0.108),
                tapered((-0.03, -0.065, 0.03), (-0.03, -0.07, 0.22), 0.105, 0.108),
                ellipsoid((0.06, 0.13, 0.11), (0.035, 0, 0.13), 5),
                tapered((-0.03, -0.13, 0.26), (-0.03, 0.13, 0.26), 0.072, 0.072),
            ]
        )
        add("jacket", finish(jacket, 48_000, 10))
        for s in (1, -1):
            add("hardware", disc(0.05, 0.03, (-0.03, s * 0.175, 0.26), (0, 1, 0)))
            targets((-0.03, s * 0.191, 0.26), (0, s, 0))
        add("skin", finish(ellipsoid((0.05, 0.05, 0.025), (-0.03, 0, 0.30), 4), 8_000, 2))
    elif n == "abdomen":
        add("skin", finish(ellipsoid((0.11, 0.155, 0.11), (-0.005, 0, 0.09), 5), 24_000, 4))
        add("hardware", disc(0.03, 0.06, (-0.12, 0, 0.09), (1, 0, 0)))
    elif n == "pelvis":
        pelvis = union(
            [
                tapered((-0.035, -0.085, 0.03), (-0.035, 0.085, 0.03), 0.108, 0.108),
                ellipsoid((0.13, 0.17, 0.08), (-0.01, 0, 0.09), 5),
            ]
        )
        add("skin", finish(pelvis, 40_000, 8))
        for s in (1, -1):
            add("hardware", disc(0.04, 0.03, (0, s * 0.19, 0), (0, 1, 0)))
            targets((0, s * 0.206, 0), (0, s, 0))
    elif n.startswith("upper_arm"):
        add("skin", finish(tapered((0, 0, -0.03), (0, 0, -0.25), 0.048, 0.04), 16_000))
        add("hardware", disc(0.034, 0.10, (0, 0, -0.28), (0, 1, 0)))
        targets((0, sg * 0.051, -0.28), (0, sg, 0), 0.018)
    elif n.startswith("lower_arm"):
        hand = union(
            [
                tapered((0, 0, -0.005), (0, 0, -0.25), 0.04, 0.03),
                ellipsoid((0.028, 0.045, 0.06), (0.005, 0, -0.32), 4),
                tapered((0.02, -sg * 0.03, -0.29), (0.045, -sg * 0.035, -0.33), 0.012, 0.01),
            ]
        )
        add("skin", finish(hand, 24_000, 6))
    elif n.startswith("thigh"):
        add("skin", finish(tapered((0, 0, -0.02), (0, 0, -0.38), 0.085, 0.058), 24_000))
        add("hardware", disc(0.05, 0.12, (0, 0, -0.42), (0, 1, 0)))
        targets((0, sg * 0.0615, -0.42), (0, sg, 0), 0.024)
    elif n.startswith("shin"):
        add("skin", finish(tapered((0, 0, -0.03), (0, 0, -0.38), 0.055, 0.04), 24_000))
        shoe = union(
            [
                tapered((-0.03, 0, -0.43), (0.2, 0, -0.528), 0.05, 0.035),
                ellipsoid((0.06, 0.045, 0.05), (0.0, 0, -0.41), 4),
            ]
        )
        add("rubber", finish(shoe, 16_000, 6))
    return {k: trimesh.util.concatenate(v) if len(v) > 1 else v[0] for k, v in parts.items()}


# -- materials as the showcase and URDF consumers see them --------------------------------------

MATERIALS = {
    "skin": ("dummy_vinyl", (0.93, 0.80, 0.55, 1.0)),
    "jacket": ("dummy_jacket", (0.08, 0.08, 0.09, 1.0)),
    "hardware": ("steel", (0.62, 0.63, 0.65, 1.0)),
    "rubber": ("rubber", (0.03, 0.03, 0.03, 1.0)),
    "target_yellow": ("target_yellow", (0.98, 0.78, 0.05, 1.0)),
    "target_black": ("target_black", (0.01, 0.01, 0.01, 1.0)),
}


# -- kinematics --------------------------------------------------------------------------------


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def forward(
    links: list[Link], root_pos, root_pitch: float, q: dict[str, float]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World (R, p) of every link: joints about the link's y axis, angle ``q[link]``."""
    pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for link in links:
        if link.parent is None:
            pose[link.name] = (rot_y(root_pitch), np.asarray(root_pos, float))
            continue
        rp, pp = pose[link.parent]
        pose[link.name] = (rp @ rot_y(q.get(link.name, 0.0)), pp + rp @ np.asarray(link.origin))
    return pose


def to_world(pose, link: str, local) -> np.ndarray:
    r, p = pose[link]
    return p + r @ np.asarray(local, float)


def arm_ik(shoulder: np.ndarray, hand: np.ndarray, l1: float, l2: float, base_pitch: float):
    """Shoulder and elbow angles (about y) putting the hand centre at ``hand`` in the
    sagittal plane, elbow below the line (flexed)."""
    d = hand - shoulder
    dx, dz = d[0], d[2]
    r = math.hypot(dx, dz)
    r = min(r, l1 + l2 - 1e-4)
    cos_e = (r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    elbow = -math.acos(max(-1.0, min(1.0, cos_e)))  # flexion is negative about y
    # world angle of the upper arm: a hanging segment rotated by a points to (-sin a, -cos a)
    phi = math.atan2(-dx, -dz)  # world angle of the shoulder->hand line
    alpha = math.atan2(l2 * math.sin(-elbow), l1 + l2 * math.cos(-elbow))
    upper_world = phi + alpha
    return upper_world - base_pitch, elbow


# -- writers -----------------------------------------------------------------------------------


def fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def capsule_origin(c: dict) -> tuple[np.ndarray, np.ndarray, float]:
    a, b = np.asarray(c["a"]), np.asarray(c["b"])
    axis = b - a
    length = float(np.linalg.norm(axis))
    z = axis / length
    rot = trimesh.geometry.align_vectors([0, 0, 1], z)[:3, :3]
    rpy = trimesh.transformations.euler_from_matrix(rot, "sxyz")
    return (a + b) / 2, np.asarray(rpy), length


def write_urdf(links: list[Link], q: dict[str, float]) -> None:
    """The URDF with the seated posture as its zero pose: joint origins carry the seated
    angles, limits are relative to them."""
    lines = ['<?xml version="1.0"?>', '<robot name="seated_occupant_dummy">']
    lines.append(
        "  <!-- Seated occupant dummy (generic 50th-percentile male). Own geometry from public"
        " anthropometry; not certified. The zero pose is the seated driving posture; joints"
        " rotate about the link y axis (lateral). Stiffness and damping: joints.yaml (scene"
        " format sidecar) and occupant.yaml (airbag extension). -->"
    )
    for name, (mat, rgba) in MATERIALS.items():
        lines.append(f'  <material name="{mat}"><color rgba="{fmt(rgba)}"/></material>')
        del name
    for link in links:
        ix, iy, iz = link.inertia
        lines.append(f'  <link name="{link.name}">')
        lines.append("    <inertial>")
        lines.append(f'      <origin xyz="{fmt(link.com)}" rpy="0 0 0"/>')
        lines.append(f'      <mass value="{link.mass:.5g}"/>')
        lines.append(
            f'      <inertia ixx="{ix:.5g}" ixy="0" ixz="0" iyy="{iy:.5g}" iyz="0" izz="{iz:.5g}"/>'
        )
        lines.append("    </inertial>")
        for part in link.parts:
            mat = MATERIALS[part][0]
            lines.append(f'    <visual name="{part}">')
            lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
            lines.append(
                f'      <geometry><mesh filename="meshes/{link.name}_{part}.obj"/></geometry>'
            )
            lines.append(f'      <material name="{mat}"/>')
            lines.append("    </visual>")
        for c in link.collision:
            lines.append("    <collision>")
            if c["type"] == "capsule":
                centre, rpy, length = capsule_origin(c)
                lines.append(f'      <origin xyz="{fmt(centre)}" rpy="{fmt(rpy)}"/>')
                lines.append(
                    # length (PyBullet) and height (NVIDIA Newton): the cylinder part
                    f'      <geometry><capsule radius="{c["r"]:.4g}" length="{length:.5g}"'
                    f' height="{length:.5g}"/></geometry>'
                )
            else:
                lines.append(f'      <origin xyz="{fmt(c["c"])}" rpy="0 0 0"/>')
                lines.append(f'      <geometry><sphere radius="{c["r"]:.4g}"/></geometry>')
            lines.append("    </collision>")
        lines.append("  </link>")
    for link in links:
        if link.parent is None:
            continue
        seat = q.get(link.name, 0.0)
        lo, hi = link.limits[0] - seat, link.limits[1] - seat
        lines.append(f'  <joint name="{joint_name(link.name)}" type="revolute">')
        lines.append(f'    <parent link="{link.parent}"/>')
        lines.append(f'    <child link="{link.name}"/>')
        lines.append(f'    <origin xyz="{fmt(link.origin)}" rpy="0 {seat:.6g} 0"/>')
        lines.append('    <axis xyz="0 1 0"/>')
        lines.append(f'    <limit lower="{lo:.4g}" upper="{hi:.4g}" effort="1000" velocity="50"/>')
        lines.append("  </joint>")
    lines.append("</robot>")
    (DUMMY / "dummy.urdf").write_text("\n".join(lines) + "\n")


JOINT_NAMES = {
    "abdomen": "lumbar_lower",
    "thorax": "lumbar_upper",
    "neck": "neck_lower",
    "head": "neck_upper",
}


def joint_name(child: str) -> str:
    if child in JOINT_NAMES:
        return JOINT_NAMES[child]
    for prefix, joint in (
        ("upper_arm", "shoulder"),
        ("lower_arm", "elbow"),
        ("thigh", "hip"),
        ("shin", "knee"),
    ):
        if child.startswith(prefix):
            return f"{joint}_{child[-1]}"
    raise KeyError(child)


JOINT_SPEC = {
    # stiffness N m/rad about the axis, damping N m s/rad (scene-format joints.yaml)
    "lumbar": {"stiffness": 400.0, "damping": 5.0},
    "neck": {"stiffness": 30.0, "damping": 1.0},
    "shoulder": {"stiffness": 10.0, "damping": 1.0},
    "elbow": {"stiffness": 5.0, "damping": 0.5},
    "hip": {"stiffness": 20.0, "damping": 2.0},
    "knee": {"stiffness": 15.0, "damping": 1.0},
}
JOINT_EXTRA = {
    # airbag extension: the neck is stiffer in flexion than in extension and stiffens
    "neck": {"extension_stiffness": 20.0, "cubic": 100.0},
}


def write_sidecars(links: list[Link]) -> None:
    """``joints.yaml`` (scene format, section 2) and ``occupant.yaml`` (what the airbag
    extension adds: nonlinear neck, joint penalties, chest, contact, landmarks, looks)."""
    names = [joint_name(link.name) for link in links if link.parent is not None]
    joints = {j: {**JOINT_SPEC[j.split("_")[0]], "rest": 0.0} for j in names}
    header = (
        "# Joint stiffness (N m/rad) and damping (N m s/rad) of dummy.urdf, scene format v1\n"
        "# sidecar. Rest angles are the URDF zero pose (the seated posture). Sources: README.md.\n"
    )
    (DUMMY / "joints.yaml").write_text(
        header + yaml.safe_dump({"defaults": {"damping": 0.5}, "joints": joints}, sort_keys=False)
    )
    side = {"l": 1.0, "r": -1.0}
    data = {
        "frontier": 1,
        "about": (
            "Seated occupant dummy (generic 50th-percentile male), airbag extension data: "
            "what joints.yaml cannot say. Points are in the named link's frame (m)."
        ),
        # links stay rigid by springs at this frequency; joints hold their points and axes
        # with position_stiffness and their limits with a cubic barrier
        "rigid": {"frequency_hz": 400.0},
        "joint_defaults": {"position_stiffness": 5.0e6, "limit_stiffness": 2.0e3},
        "joints": {
            j: dict(JOINT_EXTRA[j.split("_")[0]]) for j in names if j.split("_")[0] in JOINT_EXTRA
        },
        "chest": {
            "link": "thorax",
            "point": [0.075, 0.0, 0.14],
            "axis": [1.0, 0.0, 0.0],
            "mass": STERNUM_MASS,
            "stiffness": 6.0e4,
            "cubic": 1.2e7,
            "damping": 500.0,
            "transverse_stiffness": 1.0e6,
            "plate": {"half_width": 0.06, "radius": 0.035},
        },
        "contact": {
            "stiffness": 5.0e6,
            "radius": 0.006,
            # the folded pack (one fold direction, wider than a real module) overlaps the
            # forearms on the rim before it inflates
            "cushion_exclude": ["lower_arm_l", "lower_arm_r"],
        },
        "landmarks": {
            **{
                f"shoulder_belt_{s}": {"link": "thorax", "point": [0.0, sg * 0.10, 0.31]}
                for s, sg in side.items()
            },
            **{
                f"lower_chest_{s}": {"link": "thorax", "point": [0.04, sg * 0.10, 0.04]}
                for s, sg in side.items()
            },
            **{
                f"hip_belt_{s}": {"link": "pelvis", "point": [0.05, sg * 0.15, 0.0]}
                for s, sg in side.items()
            },
            **{f"hand_{s}": {"link": f"lower_arm_{s}", "point": [0.0, 0.0, -0.33]} for s in side},
            "head_cg": {"link": "head", "point": [0.02, 0.0, 0.07]},
        },
        # the look of each visual mesh of a link, in the URDF's order
        "looks": {link.name: [MATERIALS[part][0] for part in link.parts] for link in links},
    }
    header = (
        "# Airbag extension data for dummy.urdf: nonlinear neck, joint penalties, the sternum\n"
        "# (chest deflection), contact, landmarks for belt and hands, looks. README.md.\n"
    )
    (DUMMY / "occupant.yaml").write_text(header + yaml.safe_dump(data, sort_keys=False))


def write_usd(links: list[Link], seated, q: dict[str, float]) -> None:
    """The articulation in OpenUSD, posed seated (pelvis at the origin)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    path = DUMMY / "dummy.usdc"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/SeatedOccupantDummy")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetDocumentation(
        "Seated occupant dummy (generic 50th-percentile male); not certified. Joint stiffness "
        "and damping: dummy.frontier.yaml."
    )
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    looks = {}
    for part, (mat, rgba) in MATERIALS.items():
        m = UsdShade.Material.Define(stage, f"/SeatedOccupantDummy/Looks/{mat}")
        sh = UsdShade.Shader.Define(stage, f"/SeatedOccupantDummy/Looks/{mat}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
            0.3 if part in ("hardware",) else 0.5
        )
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        looks[part] = m
    for link in links:
        r, p = seated[link.name]
        xf = UsdGeom.Xform.Define(stage, f"/SeatedOccupantDummy/{link.name}")
        m4 = np.eye(4)
        m4[:3, :3], m4[:3, 3] = r, p
        xf.AddTransformOp().Set(Gf.Matrix4d(m4.T.tolist()))
        prim = xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(link.mass)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*link.com))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*link.inertia))
        for part, mesh in link.parts.items():
            g = UsdGeom.Mesh.Define(stage, f"/SeatedOccupantDummy/{link.name}/visual_{part}")
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.vertices.astype(np.float32)))
            g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray(mesh.faces.reshape(-1).tolist()))
            g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(looks[part])
        for k, c in enumerate(link.collision):
            cp = f"/SeatedOccupantDummy/{link.name}/collision_{k}"
            if c["type"] == "capsule":
                centre, _, length = capsule_origin(c)
                a, b = np.asarray(c["a"]), np.asarray(c["b"])
                cap = UsdGeom.Capsule.Define(stage, cp)
                cap.CreateRadiusAttr(c["r"])
                cap.CreateHeightAttr(length)
                cap.CreateAxisAttr("Z")
                rot = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / length)
                rot[:3, 3] = centre
                cap.AddTransformOp().Set(Gf.Matrix4d(rot.T.tolist()))
                gprim = cap
            else:
                sp = UsdGeom.Sphere.Define(stage, cp)
                sp.CreateRadiusAttr(c["r"])
                sp.AddTranslateOp().Set(Gf.Vec3d(*c["c"]))
                gprim = sp
            gprim.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(gprim.GetPrim())
        if link.parent is not None:
            j = UsdPhysics.RevoluteJoint.Define(
                stage, f"/SeatedOccupantDummy/joints/{joint_name(link.name)}"
            )
            j.CreateBody0Rel().SetTargets([f"/SeatedOccupantDummy/{link.parent}"])
            j.CreateBody1Rel().SetTargets([f"/SeatedOccupantDummy/{link.name}"])
            half = 0.5 * q.get(link.name, 0.0)
            j.CreateLocalPos0Attr(Gf.Vec3f(*link.origin))
            j.CreateLocalRot0Attr(Gf.Quatf(math.cos(half), 0.0, math.sin(half), 0.0))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            j.CreateAxisAttr("Y")
            j.CreateLowerLimitAttr(math.degrees(link.limits[0] - q.get(link.name, 0.0)))
            j.CreateUpperLimitAttr(math.degrees(link.limits[1] - q.get(link.name, 0.0)))
    stage.GetRootLayer().Save()


def write_obj(mesh: trimesh.Trimesh, path: Path) -> None:
    v = "\n".join(f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in mesh.vertices)
    f = "\n".join(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces)
    path.write_text(f"# {path.stem}\n{v}\n{f}\n")


# -- the steering wheel and the airbag module -------------------------------------------------

MODULE = ROOT / "module"
# the module's can (inner half height along the wheel's vertical, half width across, depth
# from the cushion's retainer plate to the cover) and the cover: two flaps on hinges at the
# can's top and bottom edges, joined by a tear seam across the middle
CAN = {"half_height": 0.08, "half_width": 0.09, "depth": 0.065, "wall": 0.004}
COVER = {"thickness": 0.004, "mass": 0.06, "hinge_stiffness": 0.5, "hinge_damping": 0.02}


def slab(half, smooth: int = 4) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=2 * np.asarray(half, float))
    m = m.subdivide_loop(2)
    trimesh.smoothing.filter_taubin(m, iterations=smooth)
    return m


def placed(m: trimesh.Trimesh, rot: np.ndarray, centre) -> trimesh.Trimesh:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = centre
    m = m.copy()
    m.apply_transform(t)
    return m


def wheel_frame(axis: np.ndarray) -> np.ndarray:
    """Columns ``(e_u, e_v, a)``: up the wheel plane, across it (left), toward the driver
    (the cushion's frame in ``frontier_nedo_airbag.geometry.frame``)."""
    ev = np.array([0.0, 1.0, 0.0])
    eu = np.cross(ev, axis)
    return np.stack((eu, ev, axis), axis=1)


def write_module(hub: np.ndarray, axis: np.ndarray, rim_radius: float) -> dict:
    """The steering wheel's static parts (``seat/steering_hub.obj``: spokes, column,
    housing) and the airbag module as a URDF in vehicle coordinates (``module/module.urdf``:
    a fixed can with walls, two cover flaps on revolute hinges). Returns the module's data
    for ``driver_seat.airbag.yaml``."""
    MODULE.mkdir(parents=True, exist_ok=True)
    (MODULE / "meshes").mkdir(exist_ok=True)
    rot = wheel_frame(axis)
    eu, ev, a = rot.T
    hh, hw, depth, wall = CAN["half_height"], CAN["half_width"], CAN["depth"], CAN["wall"]
    rim_centre = hub - axis * 0.03
    # the module is recessed in the wheel: the cover lies on the hub, the retainer plate (the
    # can's floor) one can depth behind it
    retainer = hub - axis * depth
    # spokes at 3, 9 and 6 o'clock from the housing to the rim, the column behind the hub
    parts = []
    for d in (ev, -ev, -eu):
        start = hub + d * (hw if abs(d @ ev) > 0.5 else hh) - axis * 0.01
        end = rim_centre + d * (rim_radius - 0.01)
        parts.append(tapered(start, end, 0.022, 0.013, subdivisions=3))
    column = cylinder(radius=0.03, segment=[hub - axis * 0.06, hub - axis * 0.40], sections=48)
    parts.append(column)
    # the housing around the can, its face just behind the cover
    housing = slab((hh + 0.02, hw + 0.02, 0.5 * depth), smooth=8)
    parts.append(placed(housing, rot, hub - axis * (0.5 * depth + 0.006)))
    write_obj(trimesh.util.concatenate(parts), SEAT / "steering_hub.obj")

    # the can: four walls in front of the retainer plate (the hub box of the airbag problem)
    walls = []
    for centre, half in (
        (retainer + eu * (hh + wall / 2) + a * depth / 2, (wall / 2, hw + wall, depth / 2)),
        (retainer - eu * (hh + wall / 2) + a * depth / 2, (wall / 2, hw + wall, depth / 2)),
        (retainer + ev * (hw + wall / 2) + a * depth / 2, (hh, wall / 2, depth / 2)),
        (retainer - ev * (hw + wall / 2) + a * depth / 2, (hh, wall / 2, depth / 2)),
    ):
        walls.append((np.asarray(centre), np.asarray(half)))
    can_mesh = trimesh.util.concatenate([placed(slab(h, 2), rot, c) for c, h in walls])
    write_obj(can_mesh, MODULE / "meshes" / "housing_can.obj")
    rpy = fmt(trimesh.transformations.euler_from_matrix(rot, "sxyz"))
    t = COVER["thickness"]
    plane = depth + t / 2  # the cover's mid plane along the axis
    flaps = {}
    for name, sign in (("flap_upper", 1.0), ("flap_lower", -1.0)):
        hinge = retainer + sign * eu * hh + a * plane
        centre = retainer + sign * eu * hh / 2 + a * plane
        half = (hh / 2, hw, t / 2)
        m = placed(slab(half, 6), rot, centre)
        write_obj(m, MODULE / "meshes" / f"{name}_cover.obj")
        # opening turns the seam edge toward the driver: +e_v for the upper flap
        flaps[name] = {"hinge": hinge, "centre": centre, "half": half, "axis": sign * ev}
    m_f = COVER["mass"]
    ixx = m_f / 12 * (4 * hw**2 + t**2)
    iyy = m_f / 12 * (hh**2 + t**2)
    izz = m_f / 12 * (hh**2 + 4 * hw**2)
    lines = ['<?xml version="1.0"?>', '<robot name="driver_airbag_module">']
    lines.append(
        "  <!-- Driver airbag module: a fixed can (walls in front of the retainer plate) and a"
        " cover of two flaps on hinges at the can's top and bottom edges, torn open along a"
        " seam across the middle. Vehicle coordinates (m); generated by"
        " scripts/make_dummy_assets.py. -->"
    )
    lines.append('  <material name="black_plastic"><color rgba="0.03 0.03 0.035 1"/></material>')
    lines.append('  <link name="housing">')
    lines.append("    <inertial>")
    lines.append(f'      <origin xyz="{fmt(retainer + a * depth / 2)}" rpy="{rpy}"/>')
    lines.append('      <mass value="0.8"/>')
    lines.append('      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.003"/>')
    lines.append("    </inertial>")
    lines.append('    <visual name="can">')
    lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
    lines.append('      <geometry><mesh filename="meshes/housing_can.obj"/></geometry>')
    lines.append('      <material name="black_plastic"/>')
    lines.append("    </visual>")
    for centre, half in walls:
        lines.append("    <collision>")
        lines.append(f'      <origin xyz="{fmt(centre)}" rpy="{rpy}"/>')
        lines.append(f'      <geometry><box size="{fmt(2 * half)}"/></geometry>')
        lines.append("    </collision>")
    lines.append("  </link>")
    for name, f in flaps.items():
        h = f["hinge"]
        lines.append(f'  <link name="{name}">')
        lines.append("    <inertial>")
        lines.append(f'      <origin xyz="{fmt(f["centre"] - h)}" rpy="{rpy}"/>')
        lines.append(f'      <mass value="{m_f:.4g}"/>')
        lines.append(
            f'      <inertia ixx="{ixx:.4g}" ixy="0" ixz="0" iyy="{iyy:.4g}" iyz="0"'
            f' izz="{izz:.4g}"/>'
        )
        lines.append("    </inertial>")
        lines.append('    <visual name="cover">')
        lines.append(f'      <origin xyz="{fmt(-h)}" rpy="0 0 0"/>')
        lines.append(f'      <geometry><mesh filename="meshes/{name}_cover.obj"/></geometry>')
        lines.append('      <material name="black_plastic"/>')
        lines.append("    </visual>")
        lines.append("    <collision>")
        lines.append(f'      <origin xyz="{fmt(f["centre"] - h)}" rpy="{rpy}"/>')
        lines.append(f'      <geometry><box size="{fmt(2 * np.asarray(f["half"]))}"/></geometry>')
        lines.append("    </collision>")
        lines.append("  </link>")
        lines.append(f'  <joint name="{name}_hinge" type="revolute">')
        lines.append('    <parent link="housing"/>')
        lines.append(f'    <child link="{name}"/>')
        lines.append(f'    <origin xyz="{fmt(h)}" rpy="0 0 0"/>')
        lines.append(f'    <axis xyz="{fmt(f["axis"])}"/>')
        lines.append('    <limit lower="0" upper="3.2" effort="100" velocity="200"/>')
        lines.append("  </joint>")
    lines.append("</robot>")
    (MODULE / "module.urdf").write_text("\n".join(lines) + "\n")
    hinge = {"stiffness": COVER["hinge_stiffness"], "damping": COVER["hinge_damping"]}
    (MODULE / "joints.yaml").write_text(
        "# Cover hinges of module.urdf (scene format v1 sidecar): a thin plastic hinge.\n"
        + yaml.safe_dump({"defaults": hinge}, sort_keys=False)
    )
    seam = [retainer + ev * y + a * plane for y in (-0.6 * hw, 0.0, 0.6 * hw)]
    return {
        "half_height": hh,
        "half_width": hw,
        "depth": depth,
        # the retainer plate's offset from the hub along the wheel axis (m): recessed
        "retainer": -depth,
        # the cover's tear seam: points shared by both flaps, each holding up to tear_force
        # (N) at a third of release (m) and torn at release; about 1.5 kN in all
        "seam": {
            "links": ["flap_upper", "flap_lower"],
            "points": [[round(float(v), 5) for v in p] for p in seam],
            "tear_force": 500.0,
            "release": 0.015,
        },
        "rigid_hz": 2000.0,
        "looks": {"housing": ["black_plastic"], "flap_upper": ["cover"], "flap_lower": ["cover"]},
    }


# -- the driver seat scene --------------------------------------------------------------------


def seat_scene(links: list[Link]) -> tuple[float, dict[str, float]]:
    """Seat the dummy, write the seat scene; returns the pelvis pitch and joint angles."""
    by = {link.name: link for link in links}
    h_point = np.array([0.0, 0.0, 0.0])  # the vehicle frame origin is the dummy's H-point
    pelvis_pitch = math.radians(-20.0)
    q = {
        "neck": math.radians(15.0),
        "head": math.radians(5.0),
        "thigh_l": math.radians(-80.0),
        "thigh_r": math.radians(-80.0),
        "shin_l": math.radians(55.0),
        "shin_r": math.radians(55.0),
    }
    pose = forward(links, h_point, pelvis_pitch, q)
    sternum = to_world(pose, "thorax", [0.075 + 0.035, 0, 0.14])
    column_angle = 22.0
    th = math.radians(column_angle)
    axis = np.array([-math.cos(th), 0.0, math.sin(th)])  # hub -> occupant
    hub_distance = 0.30
    # the hub 30 mm below the sternum (the column's tilt alone would put it 110 mm below):
    # the inflated cushion then spans the head's path as well as the chest's
    hub = sternum - axis * hub_distance + np.array([0.0, 0.0, 0.08])
    rim_radius = 0.19
    hands = {}
    for s, sg in (("l", 1.0), ("r", -1.0)):
        # 9 and 3 o'clock on the rim: the rim plane's horizontal diameter
        grip = hub - axis * 0.03 + np.array([0.0, sg * rim_radius, 0.0])
        sh = to_world(pose, f"upper_arm_{s}", [0, 0, 0])
        th_pitch = pelvis_pitch  # thorax pitch: lumbar joints are zero
        shoulder, elbow = arm_ik(sh, grip, 0.28, 0.33, th_pitch)
        q[f"upper_arm_{s}"] = shoulder
        q[f"lower_arm_{s}"] = elbow
        hands[s] = grip
    pose = forward(links, h_point, pelvis_pitch, q)
    for s in ("l", "r"):
        err = np.linalg.norm(to_world(pose, f"lower_arm_{s}", [0, 0, -0.33]) - hands[s])
        assert err < 0.03, f"hand {s} misses the rim by {err:.3f} m"
    # lowest points under gravity: buttocks on the seat, heels on the floor
    seat_z = to_world(pose, "pelvis", [-0.035, 0, 0.03])[2] - 0.105
    heel = to_world(pose, "shin_l", [-0.03, 0, -0.43])
    toe = to_world(pose, "shin_l", [0.20, 0, -0.528])
    floor_z = min(heel[2], toe[2]) - 0.04
    pan_angle = 12.0  # deg, seat pan raised at the front
    back_angle = 22.0  # deg from vertical
    back_point = to_world(pose, "thorax", [-0.13, 0, 0.12])
    shoulder_belt_l = to_world(pose, "thorax", [0.0, 0.10, 0.31])

    SEAT.mkdir(parents=True, exist_ok=True)

    def box(half, centre, pitch_deg) -> tuple[trimesh.Trimesh, dict]:
        m = trimesh.creation.box(extents=2 * np.asarray(half))
        m = m.subdivide_loop(2)
        trimesh.smoothing.filter_taubin(m, iterations=6)
        rot = np.eye(4)
        rot[:3, :3] = rot_y(math.radians(pitch_deg))
        m.apply_transform(rot)
        m.apply_translation(centre)
        return m, {
            "type": "box",
            "center": [round(float(v), 5) for v in centre],
            "half": [float(v) for v in half],
            "pitch_deg": pitch_deg,
        }

    pan_half = (0.25, 0.26, 0.05)
    pan_centre = np.array([0.08, 0.0, seat_z - pan_half[2]])
    pan, pan_col = box(pan_half, pan_centre, -pan_angle)
    back_half = (0.05, 0.26, 0.33)
    n_back = rot_y(math.radians(-back_angle)) @ np.array([1.0, 0, 0])
    back_centre = back_point - n_back * back_half[0] + np.array([0, 0, 0.0])
    back_centre[2] = max(back_centre[2], seat_z + 0.30)
    back, back_col = box(back_half, back_centre, -back_angle)
    floor_half = (0.45, 0.35, 0.02)
    floor_centre = np.array([0.55, 0.0, floor_z - 0.02])
    floor, floor_col = box(floor_half, floor_centre, 0.0)
    toe_half = (0.02, 0.35, 0.2)
    toe_centre = np.array([toe[0] + 0.08, 0.0, floor_z + 0.15])
    toe_pan, toe_col = box(toe_half, toe_centre, -35.0)
    # knee bolster: a padded panel 120 mm ahead of the knee joints (about 65 mm from the
    # knees), which takes the legs' forward load so the lap belt does not take it all
    knee = 0.5 * (to_world(pose, "shin_l", [0, 0, 0]) + to_world(pose, "shin_r", [0, 0, 0]))
    bolster_half = (0.04, 0.30, 0.09)
    bolster_centre = knee + np.array([0.12 + bolster_half[0], 0.0, 0.02])
    bolster, bolster_col = box(bolster_half, bolster_centre, -15.0)
    rim = trimesh.creation.torus(rim_radius, 0.014, major_sections=128, minor_sections=32)
    rot = np.eye(4)
    rot[:3, :3] = trimesh.geometry.align_vectors([0, 0, 1], axis)[:3, :3]
    rim.apply_transform(rot)
    rim.apply_translation(hub - axis * 0.03)
    module = write_module(hub, axis, rim_radius)
    for name, mesh in (
        ("seat_pan", pan),
        ("seat_back", back),
        ("floor", floor),
        ("toe_pan", toe_pan),
        ("knee_bolster", bolster),
        ("steering_rim", rim),
    ):
        write_obj(mesh, SEAT / f"{name}.obj")
    d_ring = shoulder_belt_l + np.array([-0.18, 0.08, 0.17])
    buckle = to_world(pose, "pelvis", [-0.02, -0.22, -0.02])
    lap_outer = to_world(pose, "pelvis", [-0.08, 0.24, -0.06])

    def r5(v) -> list[float]:
        return [round(float(a), 5) for a in v]

    def obstacle(name: str, col: dict) -> dict:
        return {
            "name": name,
            "mesh": f"seat/{name}.obj",
            "role": "obstacle",
            "shape": {
                "box": {
                    "center": col["center"],
                    "half": col["half"],
                    "rotate": {"axis": [0, 1, 0], "angle": f"{col['pitch_deg']} deg"},
                }
            },
        }

    # the scene: scene format v1 only, so any Frontier scene reader takes it
    scene = {
        "version": 1,
        "name": "driver_seat",
        "units": "m",
        "dt": 5.0e-4,
        "steps": 220,
        "gravity": [0.0, 0.0, -9.81],
        "bodies": [
            obstacle("seat_pan", pan_col),
            obstacle("seat_back", back_col),
            obstacle("floor", floor_col),
            obstacle("toe_pan", toe_col),
            obstacle("knee_bolster", bolster_col),
            {"name": "steering_rim", "mesh": "seat/steering_rim.obj", "role": "obstacle"},
            {"name": "steering_hub", "mesh": "seat/steering_hub.obj", "role": "obstacle"},
        ],
        "articulated": [
            {
                "name": "dummy",
                "source": "dummy/dummy.urdf",
                "joints": "dummy/joints.yaml",
                "base": "free",
                "units": "m",
                "collision": True,
                "transform": {
                    "rotate": {"axis": [0, 1, 0], "angle": f"{math.degrees(pelvis_pitch):g} deg"},
                    "translate": r5(h_point),
                },
            },
            {
                "name": "module",
                "source": "module/module.urdf",
                "joints": "module/joints.yaml",
                "base": "fixed",
                "units": "m",
                "collision": True,
            },
        ],
    }

    def pad(k: float, c: float, links: list[str], look: str) -> dict:
        return {"stiffness": k, "damping": c, "links": links, "look": look}

    # what the airbag problem adds to the scene: wheel, belts, hands, padded surfaces
    airbag = {
        "scene": "driver_seat.yaml",
        "occupant": "dummy",
        "occupant_data": "dummy/occupant.yaml",
        "steering": {
            "hub": r5(hub),
            "column_angle_deg": column_angle,
            "rim_radius": rim_radius,
            "hub_distance": hub_distance,
            "module": module,
        },
        "obstacles": {
            "seat_pan": pad(2.0e4, 400.0, ["pelvis", "thigh_l", "thigh_r"], "seat_foam"),
            # firm foam over the seat-back frame, damped: the rebound does not sink into it
            "seat_back": pad(6.0e4, 1500.0, ["pelvis", "abdomen", "thorax", "head"], "seat_foam"),
            "floor": pad(1.0e5, 500.0, ["shin_l", "shin_r"], "carpet"),
            "toe_pan": pad(1.0e5, 500.0, ["shin_l", "shin_r"], "carpet"),
            # a padded panel about 65 mm ahead of the knees takes the legs' forward load
            "knee_bolster": pad(
                1.0e5, 800.0, ["thigh_l", "thigh_r", "shin_l", "shin_r"], "black_plastic"
            ),
            "steering_rim": {"look": "rubber"},
            "steering_hub": {"look": "black_plastic"},
        },
        "grip": {
            "hand_l": {"point": r5(hands["l"]), "stiffness": 5.0e3, "max_force": 150.0},
            "hand_r": {"point": r5(hands["r"]), "stiffness": 5.0e3, "max_force": 150.0},
        },
        "belts": {
            "shoulder": {
                "path": [
                    {"anchor": r5(d_ring)},
                    {"landmark": "shoulder_belt_l"},
                    {"landmark": "chest"},
                    {"landmark": "lower_chest_r"},
                    {"anchor": r5(buckle)},
                ],
                "stiffness": 8.0e4,
                "load_limit": 4.5e3,
                "preload": 50.0,
            },
            "lap": {
                "path": [
                    {"anchor": r5(lap_outer)},
                    {"landmark": "hip_belt_l"},
                    {"landmark": "hip_belt_r"},
                    {"anchor": r5(buckle)},
                ],
                "stiffness": 1.5e5,
                "preload": 50.0,
            },
        },
    }
    del by
    header = (
        "# Generic driver seat (left-hand drive) with the seated occupant dummy (generic\n"
        "# 50th-percentile male), scene format v1. Vehicle frame: x forward, y left, z up,\n"
        "# metres, origin at the dummy's H-point; the crash pulse moves this frame. Generated by\n"
        "# scripts/make_dummy_assets.py.\n"
    )
    (ROOT / "driver_seat.yaml").write_text(header + yaml.safe_dump(scene, sort_keys=False))
    header = (
        "# The airbag problem's additions to driver_seat.yaml: steering wheel, belts, hands on\n"
        "# the rim, contact stiffness of the padded surfaces and the links each one touches.\n"
        "# Generated by scripts/make_dummy_assets.py.\n"
    )
    (ROOT / "driver_seat.airbag.yaml").write_text(header + yaml.safe_dump(airbag, sort_keys=False))
    return pelvis_pitch, q


def main() -> None:
    DUMMY.mkdir(parents=True, exist_ok=True)
    (DUMMY / "meshes").mkdir(exist_ok=True)
    links = build_links()
    total = sum(link.mass for link in links) + STERNUM_MASS
    assert abs(total - BODY_MASS) < 0.05, total
    for link in links:
        link.parts = visuals(link)
        for part, mesh in link.parts.items():
            write_obj(mesh, DUMMY / "meshes" / f"{link.name}_{part}.obj")
        faces = sum(len(m.faces) for m in link.parts.values())
        print(f"{link.name:12s} {link.mass:6.2f} kg  {faces:7d} faces")
    pitch, q = seat_scene(links)
    write_urdf(links, q)
    write_sidecars(links)
    write_usd(links, forward(links, (0, 0, 0), pitch, q), q)
    print(f"total {total:.2f} kg")


if __name__ == "__main__":
    main()
