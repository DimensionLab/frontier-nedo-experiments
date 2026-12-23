# SPDX-License-Identifier: Apache-2.0
"""Learned-only evaluation of an airbag/dummy checkpoint against the float64 reference.

usage: evaluate_dummy.py <checkpoint> <out.json> [--max-iterations N] [--iterations N]
       [--ratio R] [--steps S] [--device cpu|cuda] [--no-precise] [--case nominal]
The reference trajectory is cached next to this script (ref-<case>-<steps>.pt).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from frontier.solvers import Acceptance, build_problem
from frontier_train.learned_solver.rollout import run_case, run_reference

from frontier_nedo_airbag.dummy import injury_summary
from frontier_nedo_airbag.study import load_nedo

HERE = Path(__file__).parent
CFG = HERE.parent / "src" / "frontier_nedo_airbag" / "configs" / "airbag-dummy.yaml"


def case_params(name: str) -> dict:
    cfg = yaml.safe_load(CFG.read_text())
    for c in cfg["eval"]["cases"]:
        if c["name"] == name:
            return dict(c["params"])
    raise KeyError(name)


def build(params: dict, device: str):
    gen = torch.Generator().manual_seed(1234)
    return build_problem("airbag/dummy", params, gen, torch.device(device))


def rows(signals: dict[str, list[float]]) -> list[dict[str, float]]:
    n = len(next(iter(signals.values())))
    return [{k: float(v[i]) for k, v in signals.items() if len(v) == n} for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--case", default="nominal")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--max-iterations", type=int, default=60)
    ap.add_argument("--ratio", type=float, default=0.05)
    ap.add_argument("--acceptance", default="force")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-precise", action="store_true")
    ap.add_argument("--no-reference", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    params = case_params(a.case)

    ref = None
    if not a.no_reference:
        cache = HERE / f"ref-{a.case}-{a.steps}.pt"
        if cache.exists():
            ref = torch.load(cache, weights_only=False)
        else:
            t0 = time.perf_counter()
            r = run_reference(build(params, "cpu"), steps=a.steps, record=False)
            ref = {
                "frames": [np.asarray(f, np.float64) for f in r["frames"]],
                "times": r["times"],
                "signals": r["signals"],
                "seconds": time.perf_counter() - t0,
            }
            torch.save(ref, cache)
            print(f"reference: {ref['seconds']:.0f} s", flush=True)

    problem = build(params, a.device)
    solver = load_nedo(a.checkpoint, a.device)
    t0 = time.perf_counter()
    res = run_case(
        problem,
        solver,
        iterations=a.iterations,
        steps=a.steps,
        record=False,
        mode="learned",
        acceptance=Acceptance(ratio=a.ratio, mode=a.acceptance),
        max_iterations=a.max_iterations,
        precise=not a.no_precise,
    )
    seconds = time.perf_counter() - t0
    reps = res["reports"]
    done = len(reps)
    passed = [bool(r.passed) for r in reps]
    its = np.asarray([r.iterations for r in reps], float)
    ratios = np.asarray([r.ratio for r in reps], float)
    out: dict = {
        "checkpoint": a.checkpoint,
        "case": a.case,
        "settings": vars(a),
        "substeps_done": done,
        "failed": res["failed"],
        "pass_fraction": float(np.mean(passed)) if passed else 0.0,
        "failed_substeps": [i + 1 for i, p in enumerate(passed) if not p],
        "fallback_fraction": float(np.mean([r.fell_back for r in reps])) if reps else 0.0,
        "iterations": {
            "mean": float(its.mean()),
            "p90": float(np.quantile(its, 0.9)),
            "max": float(its.max()),
        },
        "residual_ratio": {
            "p50": float(np.nanquantile(ratios, 0.5)),
            "p90": float(np.nanquantile(ratios, 0.9)),
            "max": float(np.nanmax(ratios)),
        },
        "ms_per_substep": 1e3 * seconds / max(done, 1),
        "ms_per_iteration": 1e3 * seconds / max(its.sum(), 1),
    }
    try:
        out["injury_learned"] = injury_summary(res["times"], rows(res["signals"]))
    except Exception as exc:  # noqa: BLE001
        out["injury_learned"] = {"error": repr(exc)}
    if ref is not None:
        n = min(len(ref["frames"]), len(res["frames"]))
        per_frame = []
        for i in range(n):
            d = np.linalg.norm(np.asarray(res["frames"][i], np.float64) - ref["frames"][i], axis=-1)
            per_frame.append(float(d.max()))
        pf = np.asarray(per_frame) * 1e3
        scene = getattr(problem, "scene", None)
        if scene is not None and hasattr(scene, "offsets"):
            by_body = {}
            offs = list(scene.offsets) + [len(ref["frames"][0])]
            for b, lo, hi in zip(scene.bodies, offs[:-1], offs[1:], strict=False):
                d = max(
                    float(
                        np.linalg.norm(
                            np.asarray(res["frames"][i], np.float64)[lo:hi]
                            - ref["frames"][i][lo:hi],
                            axis=-1,
                        ).max(initial=0.0)
                    )
                    for i in range(n)
                )
                by_body[getattr(b, "name", str(lo))] = round(1e3 * d, 4)
            out["error_max_mm_by_body"] = by_body
        out["error_mm"] = {
            "max": float(pf.max()),
            "p90": float(np.quantile(pf, 0.9)),
            "p50": float(np.quantile(pf, 0.5)),
            "final": float(pf[-1]),
            "per_substep_every_10": [round(float(v), 4) for v in pf[::10]],
        }
        out["injury_reference"] = injury_summary(ref["times"], rows(ref["signals"]))
        il, ir = out["injury_learned"], out["injury_reference"]
        out["injury_rel_err"] = {
            k: (il[k] - ir[k]) / ir[k]
            for k in ir
            if k in il and isinstance(ir[k], float) and math.isfinite(ir[k]) and ir[k] != 0
        }
        out["reference_seconds"] = ref.get("seconds")
    Path(a.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in out if k not in ("settings",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
