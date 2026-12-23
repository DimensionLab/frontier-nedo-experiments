# SPDX-License-Identifier: Apache-2.0
"""Whole rollouts of ``airbag/dummy`` against a reference trajectory.

A rollout is the positions of the solved vertices after every substep with the problem's
signals. :func:`read` takes one from a Frontier prediction store (the
``predictions/<case>.zarr.tar`` of a learned-solver run, also ``<case>.reference.zarr.tar``)
or from the cache ``scripts/evaluate_dummy.py`` writes. :func:`compare` reports how far a
learned rollout is from the reference:

- per substep, the largest vertex distance on the cushion and on every other body;
- the same over the time windows of :func:`windows` (before and after ignition);
- the cushion's signals (pressure, volume, gas mass, deployed depth, torso contact force)
  and the injury summary, side by side.

Read the positions with the reference's own spread in mind. The nominal case's float64
reference, started 1e-7 m from its start, stays within 0.004 mm of itself for 189 substeps
and is 0.6 to 3.3 mm away from substep 190 on: from there no solver is within 2 mm of one
reference trajectory by its accuracy alone, and the signals are what two converged solvers
share.
"""

from __future__ import annotations

import math
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

#: signals of the cushion that two converged rollouts share when their vertices do not
CUSHION_SIGNALS = ("pressure_kpa", "volume_l", "gas_mass_g", "deploy_depth_mm", "torso_force_n")
#: bound on the position error (mm), as the evaluation cases' ``tolerance``
BOUND_MM = 2.0

Bodies = dict[str, tuple[int, int]]


def read(path: str | Path) -> dict[str, Any]:
    """``frames`` (T, N, 3; float64), ``times`` (T,), ``signals`` (name -> (T,)) and, from a
    prediction store, ``bodies`` (name -> first and one-past-last vertex) of a rollout."""
    path = Path(path)
    if path.suffix == ".pt":
        import torch

        data = torch.load(path, weights_only=False)
        return {
            "frames": np.stack([np.asarray(f, dtype=np.float64) for f in data["frames"]]),
            "times": np.asarray(data["times"], dtype=np.float64),
            "signals": {k: np.asarray(v, dtype=np.float64) for k, v in data["signals"].items()},
            "bodies": data.get("bodies"),
        }
    if path.name.endswith(".tar"):
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(path) as tar:
                tar.extractall(tmp, filter="data")
            return _read_store(next(Path(tmp).glob("*.zarr")))
    return _read_store(path)


def _read_store(store: Path) -> dict[str, Any]:
    import zarr

    root: Any = zarr.open(str(store), mode="r")
    points = np.asarray(root["points_t"], dtype=np.float64)
    scene = dict(root.attrs).get("learned_solver", {})
    # attached parts and surface detail are stored after the solved vertices
    bodies = {
        b["name"]: (int(b["points"][0]), int(b["points"][1]))
        for b in scene["bodies"]
        if not b.get("detail")
    }
    solved = max(hi for _, hi in bodies.values())
    signals = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in root["signals"].arrays()}
    return {
        "frames": points[:, :solved],
        "times": np.asarray(root["times"], dtype=np.float64),
        "signals": signals,
        "bodies": bodies,
    }


def bodies_of(problem: Any) -> Bodies:
    """Vertex range of every body of a problem's scene."""
    scene = problem.scene
    ends = [int(o) for o in scene.offsets] + [int(scene.rest.shape[0])]
    return {getattr(b, "name", str(i)): (ends[i], ends[i + 1]) for i, b in enumerate(scene.bodies)}


def distances(learned: np.ndarray, reference: np.ndarray, bodies: Bodies) -> dict[str, np.ndarray]:
    """Per body and substep, the largest vertex distance between two rollouts (mm)."""
    n = min(len(learned), len(reference))
    gap = np.linalg.norm(
        np.asarray(learned[:n], np.float64) - np.asarray(reference[:n], np.float64), axis=-1
    )
    return {name: 1e3 * gap[:, lo:hi].max(axis=1, initial=0.0) for name, (lo, hi) in bodies.items()}


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "max": float(values.max()),
        "p90": float(np.quantile(values, 0.9)),
        "p50": float(np.quantile(values, 0.5)),
        "final": float(values[-1]),
    }


def windows(
    error_mm: np.ndarray, ignition: int | None = None, split: int | None = None
) -> dict[str, dict[str, float]]:
    """Statistics of a per-substep error (index 0 is the start state) over the whole
    rollout, up to ``ignition`` (the substep the inflator fires at) and after it. ``split``
    is the substep from which the reference is no longer reproducible (see the module
    documentation): the time after ignition is cut there, and one more window covers
    everything before it."""
    last = len(error_mm) - 1
    out = {"whole": _stats(error_mm)}
    if split is not None and 1 < split <= last:
        out[f"reproducible reference (substeps 1-{split - 1})"] = _stats(error_mm[1:split])
    if ignition is None or not 0 < ignition < last:
        return out
    out[f"before ignition (substeps 1-{ignition})"] = _stats(error_mm[1 : ignition + 1])
    if split is not None and ignition < split <= last:
        out[f"ignition to substep {split - 1}"] = _stats(error_mm[ignition + 1 : split])
        out[f"substeps {split}-{last}"] = _stats(error_mm[split:])
    else:
        out[f"after ignition (substeps {ignition + 1}-{last})"] = _stats(error_mm[ignition + 1 :])
    return out


def signal_errors(
    learned: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    names: tuple[str, ...] = CUSHION_SIGNALS,
) -> dict[str, dict[str, float]]:
    """Per signal: the reference's peak and final value, the learned rollout's, and the
    largest difference over the rollout, absolute and relative to the reference's peak."""
    out: dict[str, dict[str, float]] = {}
    for name in names:
        if name not in learned or name not in reference:
            continue
        a = np.asarray(learned[name], np.float64).reshape(-1)
        b = np.asarray(reference[name], np.float64).reshape(-1)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        peak = float(np.abs(b).max())
        worst = float(np.abs(a - b).max())
        out[name] = {
            "reference_peak": peak,
            "learned_peak": float(np.abs(a).max()),
            "reference_final": float(b[-1]),
            "learned_final": float(a[-1]),
            "difference_max": worst,
            "difference_max_relative": worst / peak if peak > 0 else math.nan,
        }
    return out


def _rows(signals: dict[str, np.ndarray], n: int) -> list[dict[str, float]]:
    keep = {k: np.asarray(v, np.float64).reshape(-1) for k, v in signals.items()}
    return [{k: float(v[i]) for k, v in keep.items() if len(v) >= n} for i in range(n)]


def injuries(rollout: dict[str, Any]) -> dict[str, float]:
    """The injury summary of a rollout's signals (:func:`.dummy.injury_summary`)."""
    from .dummy import injury_summary

    times = [float(t) for t in rollout["times"]]
    return injury_summary(times, _rows(rollout["signals"], len(times)))


def compare(
    learned: dict[str, Any],
    reference: dict[str, Any],
    *,
    bodies: Bodies | None = None,
    ignition: int | None = None,
    split: int | None = None,
    bound_mm: float = BOUND_MM,
) -> dict[str, Any]:
    """A learned rollout against a reference rollout of the same case (both from
    :func:`read`): position errors per body and window, the first substep above
    ``bound_mm``, the cushion's signals and the injury values with their relative
    differences. ``start_difference_mm_by_body`` is the distance at the start state. A
    link that is symmetric about an axis (the neck) can start with its frame points turned
    about that axis: they lie on its principal axes of inertia, and which two of them span the
    symmetric plane depends on the machine. That is the same pose, not an error."""
    bodies = bodies or learned.get("bodies") or reference.get("bodies")
    if not bodies:
        raise ValueError("no body ranges: pass bodies=bodies_of(problem)")
    per_body = distances(learned["frames"], reference["frames"], bodies)
    cushion = per_body["cushion"]
    others = {k: v for k, v in per_body.items() if k != "cushion"}
    other = np.max(np.stack(list(others.values())), axis=0) if others else np.zeros_like(cushion)
    above = np.flatnonzero(cushion > bound_mm)
    out: dict[str, Any] = {
        "substeps": int(len(cushion) - 1),
        "bound_mm": bound_mm,
        "cushion_error_mm": windows(cushion, ignition, split),
        "cushion_error_mm_per_substep": [round(float(v), 4) for v in cushion],
        "cushion_within_bound_until_substep": int(above[0] - 1)
        if len(above)
        else int(len(cushion) - 1),
        "cushion_substeps_within_bound": float(np.mean(cushion[1:] <= bound_mm)),
        "other_bodies_error_mm": {"max": float(other.max()), "final": float(other[-1])},
        "error_max_mm_by_body": {k: round(float(v.max()), 4) for k, v in per_body.items()},
        "start_difference_mm_by_body": {k: round(float(v[0]), 4) for k, v in per_body.items()},
        "cushion_signals": signal_errors(learned["signals"], reference["signals"]),
    }
    try:
        mine, theirs = injuries(learned), injuries(reference)
    except (KeyError, ValueError):  # a rollout without the dummy's signals
        return out
    out["injury_learned"] = mine
    out["injury_reference"] = theirs
    out["injury_relative_error"] = {
        k: (mine[k] - v) / v
        for k, v in theirs.items()
        if k in mine and isinstance(v, float) and math.isfinite(v) and v != 0
    }
    return out
