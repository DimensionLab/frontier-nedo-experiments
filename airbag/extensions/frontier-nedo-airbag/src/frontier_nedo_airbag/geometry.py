# SPDX-License-Identifier: Apache-2.0
"""Cushion meshes and their starting shapes: flat-packed, accordion-folded or inflated.

Local cushion coordinates are ``(u, v, s)``: ``u, v`` in the panel plane, ``s`` along the
deployment axis from the hub toward the occupant. A cushion is two circular panels stitched
at the rim. The rest shape (zero membrane strain) is a shallow double cone of height ``gap``;
each panel is cut flat, and the cone slope changes panel lengths by ``gap^2 / (8 R^2)``
(under 0.01 %).

Starting shapes:

- *flat-packed*: the rest shape.
- *folded*: an accordion fold across ``u``. Outside a flat strip over the retainer, both
  panels are pleated with faces that run at ``acos(compression)`` to the panel plane, so the
  folded width is ``compression`` times the flat width. The creases lie on mesh lines, so
  the folded cushion is unstrained. It is one fold direction, not a production fold
  pattern (those also fold across ``v`` and tuck the rim).
- *inflated*: each panel mapped onto a spherical cap with the same meridian length, the
  shape of a round cushion near full volume. Circles of the panel shrink by up to
  ``sin(phi) / phi`` (16 % at the rim for ``phi = 1``); real fabric wrinkles there, the
  coarse membrane carries it as compression until pressure reshapes it.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def _zip_lines(left: list[int], lv: list[float], right: list[int], rv: list[float]) -> list:
    """Triangles of the strip between two open vertex lines sorted by ``v``."""
    tris: list[tuple[int, int, int]] = []
    i = j = 0
    while i < len(left) - 1 or j < len(right) - 1:
        advance_right = i >= len(left) - 1 or (j < len(right) - 1 and rv[j + 1] <= lv[i + 1])
        if advance_right:
            tris.append((left[i], right[j], right[j + 1]))
            j += 1
        else:
            tris.append((left[i], right[j], left[i + 1]))
            i += 1
    return tris


def cushion_mesh(
    radius: float, cells: int, gap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two panels stitched at the rim as a shallow double cone of height ``gap``.

    Every panel vertex lies on one of ``cells + 1`` lines ``u = const`` (spacing
    ``h = 2 R / cells``), ``h`` apart along each line, and every triangle spans one strip
    between neighbouring lines, so a fold along the lines strains no triangle. Returns local
    points ``(u, v, s)``, outward-wound triangles, a boolean mask of the rear (hub-side)
    panel (the rim seam belongs to it) and the line index of every point.
    """
    if cells % 2:
        raise ValueError("cells must be even (a line runs through the centre)")
    h = 2.0 * radius / cells
    pts: list[tuple[float, float, float]] = []
    rear: list[bool] = []
    column: list[int] = []

    def add(u: float, v: float, back: bool, k: int) -> int:
        r = min(math.hypot(u, v), radius)
        s = 0.5 * gap * r / radius
        pts.append((u, v, s if back else gap - s))
        rear.append(back)
        column.append(k)
        return len(pts) - 1

    lines_v: list[list[float]] = []
    for k in range(cells + 1):
        u = -radius + k * h
        top = math.sqrt(max(radius * radius - u * u, 0.0))
        inner = [j * h for j in range(-cells, cells + 1) if abs(j * h) < top - 0.3 * h]
        lines_v.append([-top, *inner, top] if top > 1e-9 else [0.0])
    rim: list[dict[float, int]] = []
    back_ids: list[list[int]] = []
    for k, vs in enumerate(lines_v):
        u = -radius + k * h
        ids = [add(u, v, True, k) for v in vs]
        back_ids.append(ids)
        rim.append({vs[0]: ids[0], vs[-1]: ids[-1]})
    front_ids: list[list[int]] = []
    for k, vs in enumerate(lines_v):
        u = -radius + k * h
        ids = [rim[k][v] if v in rim[k] else add(u, v, False, k) for v in vs]
        front_ids.append(ids)
    tris_b: list[tuple[int, int, int]] = []
    tris_f: list[tuple[int, int, int]] = []
    for k in range(cells):
        tris_b += _zip_lines(back_ids[k], lines_v[k], back_ids[k + 1], lines_v[k + 1])
        tris_f += _zip_lines(front_ids[k], lines_v[k], front_ids[k + 1], lines_v[k + 1])
    p = np.asarray(pts)

    def orient(t: np.ndarray, sign: float) -> np.ndarray:
        n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        flip = n[:, 2] * sign < 0
        t = t.copy()
        t[flip] = t[flip][:, [0, 2, 1]]
        return t

    tris = np.concatenate((orient(np.asarray(tris_b), -1.0), orient(np.asarray(tris_f), 1.0)))
    return p, tris, np.asarray(rear), np.asarray(column)


def accordion_fold(
    local: np.ndarray,
    column: np.ndarray,
    cells: int,
    *,
    compression: float,
    pleat_columns: int = 1,
    strip_columns: int = 2,
) -> np.ndarray:
    """Accordion-fold the panels across ``u`` with creases on the mesh lines.

    The middle ``2 strip_columns`` strips stay flat over the retainer. Outside, faces of
    ``pleat_columns`` strips alternate in slope, so the folded width is ``compression``
    times the flat width and no triangle is strained.
    """
    if compression >= 1.0:
        return local.copy()
    h = abs(local[:, 0].max() - local[:, 0].min()) / cells
    centre = cells // 2
    j = np.abs(column - centre) - strip_columns
    outside = j > 0
    jj = np.where(outside, j, 0)
    face, within = np.divmod(jj, pleat_columns)
    rise = math.sqrt(max(1.0 - compression * compression, 0.0)) * h
    height = np.where(face % 2 == 0, within, pleat_columns - within) * rise
    out = local.copy()
    u = local[:, 0]
    strip = strip_columns * h
    out[:, 0] = np.where(outside, np.sign(u) * (strip + compression * jj * h), u)
    out[:, 2] = local[:, 2] + np.where(outside, height, 0.0)
    return out


def folded_thickness(gap: float, compression: float, pleat: float) -> float:
    """Depth of the folded stack along the deployment axis (m); ``pleat`` is the face length."""
    rise = math.sqrt(max(1.0 - compression * compression, 0.0)) if compression < 1.0 else 0.0
    return gap + rise * pleat


def inflate(local: np.ndarray, rear: np.ndarray, radius: float, angle: float) -> np.ndarray:
    """Map both panels onto spherical caps of half-angle ``angle`` (rad), meridians kept."""
    rs = radius / angle
    h = rs * (1.0 - math.cos(angle))
    r = np.hypot(local[:, 0], local[:, 1])
    phi = r / rs
    scale = np.where(r > 1e-12, rs * np.sin(phi) / np.maximum(r, 1e-12), 1.0)
    out = np.empty_like(local)
    out[:, 0] = local[:, 0] * scale
    out[:, 1] = local[:, 1] * scale
    cap = rs * (1.0 - np.cos(phi))
    out[:, 2] = np.where(rear, cap, 2.0 * h - cap)
    return out


def inflated_depth(radius: float, angle: float) -> float:
    """Depth (m) of the inflated cushion along the axis: two cap heights."""
    return 2.0 * radius / angle * (1.0 - math.cos(angle))


def frame(column_angle_deg: float) -> torch.Tensor:
    """Rows ``(e_u, e_v, a)``: ``a`` points from the hub toward the occupant, tilted up."""
    th = math.radians(column_angle_deg)
    a = torch.tensor([-math.cos(th), 0.0, math.sin(th)], dtype=torch.float64)
    ev = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    eu = torch.linalg.cross(ev, a)
    return torch.stack((eu, ev, a))
