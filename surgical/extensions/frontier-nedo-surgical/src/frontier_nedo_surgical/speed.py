# SPDX-License-Identifier: Apache-2.0
"""How fast the guidewire steps: the learned step eager and compiled, the classical solvers.

One insertion of the example's vessel (the film case) at a given push speed, stepped by

- ``eager``: the SDK's :func:`frontier.solvers.solve` (the deployed settings: at least
  ``GUIDEWIRE_ITERATIONS`` learned updates, then until force-balance acceptance at 0.05,
  at most ``GUIDEWIRE_MAX_ITERATIONS``, float64 state);
- ``compiled``: the same step as compiled graphs (``frontier_deploy.compiled_step``) with
  the windowed vessel search, optionally warm-started;
- ``onnx``: the same step exported as one ONNX graph with the learned iterations in a loop,
  run by ONNX Runtime (one call per step).

Every ``check`` steps each path's step is compared with the float64 reference
(:func:`~frontier_nedo_surgical.guidewire.bounded_newton` to 1e-7 of the start residual) from
the same state, and L-BFGS (the SDK's ``minimise``) and the bounded Newton method are timed
from that state to the acceptance tolerance. Times are CPU time of the process
(``time.process_time``) on CPUs and wall time on GPUs.

    python -m frontier_nedo_surgical.speed --speed 0.006 --steps 600 --out film.json

As a Frontier run (``task: guidewire_speed``, ``configs/guidewire-speed.yaml``) it runs a
list of cases on the environment's CPU and GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from frontier.solvers import Acceptance, build_problem, solve
from frontier.solvers.run import minimise, precise_state, reference

from .guidewire import bounded_newton
from .learned import (
    GUIDEWIRE_CONTACT_WINDOW,
    GUIDEWIRE_ITERATIONS,
    GUIDEWIRE_MAX_ITERATIONS,
    guidewire_solver,
)

#: the film case of the interactive example (configs/surgical-guidewire-long.yaml)
FILM = {
    "roll_rate": 2.0, "vessel_radius": 0.002, "bend_radius_1": 0.02, "bend_angle_1": 1.2,
    "bend_radius_2": 0.015, "bend_angle_2": 0.8, "tip_angle": 0.6, "tip_start": -0.01,
    "friction": 0.1,
}  # fmt: skip
RATIO = 0.05
PATHS = ("eager", "compiled", "onnx")


def _problem(speed: float, steps: int, window: int, device: str = "cpu") -> Any:
    params: dict[str, Any] = {**FILM, "speed": speed, "steps": steps, "contact_window": window}
    return build_problem(
        "surgical/guidewire_insertion", params, torch.Generator().manual_seed(0), device
    )


class _Clock:
    """CPU time of the process on a CPU; wall time after a device sync on a GPU."""

    def __init__(self, device: str) -> None:
        self.gpu = device.startswith("cuda")

    def __enter__(self) -> _Clock:
        if self.gpu:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter() if self.gpu else time.process_time()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.gpu:
            torch.cuda.synchronize()
        now = time.perf_counter() if self.gpu else time.process_time()
        self.ms = 1e3 * (now - self.t0)


def _summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    ms = np.array([r[f"{key}_ms"] for r in rows if f"{key}_ms" in r])
    if not ms.size:
        return {}
    it = np.array([r[f"{key}_iterations"] for r in rows if f"{key}_iterations" in r])
    passed = [r[f"{key}_passed"] for r in rows if f"{key}_passed" in r]
    err = np.array([r[f"{key}_error_mm"] for r in rows if f"{key}_error_mm" in r])
    out: dict[str, Any] = {
        "ms_p50": float(np.median(ms)),
        "ms_p90": float(np.percentile(ms, 90)),
        "ms_max": float(ms.max()),
        "ms_max_after_first": float(ms[1:].max()) if ms.size > 1 else float(ms.max()),
        "steps_over_16_7_ms_pct": 100.0 * float((ms > 1000.0 / 60.0).mean()),
    }
    if it.size:
        out.update(
            iterations_p50=float(np.median(it)), iterations_p90=float(np.percentile(it, 90)),
            iterations_max=int(it.max()), us_per_iteration=1e3 * float(ms.sum() / max(it.sum(), 1)),
        )  # fmt: skip
    if passed:
        out["passed_pct"] = 100.0 * float(np.mean(passed))
    if err.size:
        out.update(
            error_mm_p50=float(np.median(err)), error_mm_p90=float(np.percentile(err, 90)),
            error_mm_max=float(err.max()),
        )  # fmt: skip
    return out


def benchmark(
    speed: float,
    steps: int,
    *,
    paths: tuple[str, ...] = PATHS,
    check: int = 10,
    device: str = "cpu",
    threads: int = 1,
    warm_start: bool = True,
    window: int = GUIDEWIRE_CONTACT_WINDOW,
    classical: bool = True,
    backend: str = "inductor",
    check_every: int = 1,
    onnx_dir: str | Path | None = None,
    cuda_graphs: bool = False,
) -> dict[str, Any]:
    """Step one insertion at ``speed`` (m/s) for ``steps`` steps along every path of
    ``paths`` and return per-step rows and per-path summaries (see the module doc).
    ``threads``: CPU threads (0: all). ``cuda_graphs``: replay ``check_every`` iterations
    as one CUDA graph (CUDA only)."""
    if threads:
        torch.set_num_threads(threads)
    acc = Acceptance(RATIO)
    budget: dict[str, Any] = {
        "iterations": GUIDEWIRE_ITERATIONS,
        "max_iterations": GUIDEWIRE_MAX_ITERATIONS,
    }
    ref_problem = _problem(speed, steps, 0)
    tip = int(ref_problem.meta["tags"]["centreline"][-1])
    info: dict[str, Any] = {
        "speed": speed, "steps": steps, "device": device, "threads": torch.get_num_threads(),
        "warm_start": warm_start, "window": window, "torch": torch.__version__,
    }  # fmt: skip
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
    states: dict[str, Any] = {}
    run: dict[str, Any] = {}
    if "eager" in paths:
        run["eager"] = (guidewire_solver(), ref_problem)
        states["eager"] = ref_problem.initial()
    if "compiled" in paths or "onnx" in paths:
        from frontier_deploy.compiled_step import CompiledStep

        fast_problem = _problem(speed, steps, window, device)
        t0 = time.perf_counter()
        use = backend if "compiled" in paths else "graph"
        try:
            step = CompiledStep.build(
                guidewire_solver().to(device),
                fast_problem,
                precise=True,
                backend=use,
                cuda_graphs=cuda_graphs,
            )
        except Exception as exc:  # no compiler here (TorchInductor needs C++ on a CPU)
            if use == "graph" or device != "cpu":
                raise
            # the other paths still run; the ONNX export needs the traced graphs only
            info["compiled_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            paths = tuple(p for p in paths if p != "compiled")
            step = CompiledStep.build(guidewire_solver(), fast_problem, backend="graph",
                                      precise=True)  # fmt: skip
        info["compile_s"] = time.perf_counter() - t0
        info["graph_nodes"] = step.graph_nodes
        if "compiled" in paths:
            run["compiled"] = step
            states["compiled"] = fast_problem.initial()
        if "onnx" in paths:
            run["onnx"] = _onnx_runner(step, fast_problem, onnx_dir, threads, info)
            states["onnx"] = None
    rows: list[dict[str, Any]] = []
    clock = _Clock(device)
    cpu_clock = _Clock("cpu")
    with torch.no_grad():
        for k in range(steps):
            row: dict[str, Any] = {"step": k + 1}
            starts = dict(states)
            if "eager" in run:
                solver, problem = run["eager"]
                with cpu_clock as c:
                    states["eager"], rep = solve(
                        solver, problem, states["eager"], acceptance=acc, precise=True, **budget
                    )
                row.update(eager_ms=c.ms, eager_iterations=rep.iterations,
                           eager_passed=bool(rep.passed))  # fmt: skip
            if "compiled" in run:
                with clock as c:
                    states["compiled"], rep = run["compiled"].solve(
                        states["compiled"], acceptance=acc, warm_start=warm_start,
                        check_every=check_every, **budget,
                    )  # fmt: skip
                row.update(compiled_ms=c.ms, compiled_iterations=rep.iterations,
                           compiled_passed=bool(rep.passed))  # fmt: skip
            if "onnx" in run:
                with cpu_clock as c:
                    states["onnx"], got = run["onnx"](k, states["onnx"])
                row.update(onnx_ms=c.ms, onnx_iterations=got["iterations"],
                           onnx_passed=got["passed"])  # fmt: skip
            if check and (k % check == check - 1 or k == steps - 1):
                for key in run:
                    start, nxt = starts[key], states[key]
                    if key == "onnx":
                        start, nxt = run["onnx"].state(k), run["onnx"].state(k + 1)
                    cpu_start = type(start)(
                        start.x.detach().cpu(), None if start.v is None else start.v.detach().cpu(),
                        start.t, start.index,
                    )  # fmt: skip
                    ref, _ = reference(ref_problem, cpu_start)
                    d = (nxt.x.detach().double().cpu() - ref.x.double()).norm(dim=-1)
                    row[f"{key}_error_mm"] = 1e3 * float(d.max())
                    row[f"{key}_tip_error_mm"] = 1e3 * float(d[tip])
                if classical:
                    first = next(iter(run))
                    _classical(ref_problem, starts[first] if first != "onnx" else
                               run["onnx"].state(k), row, acc)  # fmt: skip
            rows.append(row)
    out = {"info": info, "rows": rows}
    for key in [*run, "lbfgs", "newton"]:
        out[key] = _summary(rows, key)
    if "compiled" in run:
        info["graph_records"] = run["compiled"].graph_records
    return out


def _classical(problem: Any, start: Any, row: dict[str, Any], acc: Acceptance) -> None:
    """L-BFGS and bounded Newton from ``start`` to the acceptance tolerance (float64)."""
    st = precise_state(type(start)(start.x.detach().cpu(), None if start.v is None else
                                   start.v.detach().cpu(), start.t, start.index))  # fmt: skip
    step = problem.begin(st)
    x = step.start
    problem.moved(x, step)
    r0 = float(problem.gradient(x, step).norm())
    tol = acc.ratio * acc.scale(problem, x, step, r0)
    clock = _Clock("cpu")
    with clock:
        _, used, _ = minimise(problem, x, step, max_iter=500, tolerance=tol)
    row.update(lbfgs_ms=clock.ms, lbfgs_iterations=used)
    step = problem.begin(st)
    x = step.start
    problem.moved(x, step)
    with clock:
        _, used, _ = bounded_newton(problem, x, step, tolerance=tol, max_iter=60)
    row.update(newton_ms=clock.ms, newton_iterations=used)


class _OnnxRunner:
    """The exported adaptive step run by ONNX Runtime; keeps the states it made."""

    def __init__(self, step: Any, problem: Any, path: Path, threads: int) -> None:
        from frontier_deploy.compiled_step import AdaptiveSession

        self.session = AdaptiveSession(path, threads=threads or None)
        self.step, self.problem = step, problem
        self.names = step.fns.memory_names()
        self.mem: list[Any] | None = None
        self.states = [problem.initial()]

    def __call__(self, k: int, _: Any) -> tuple[None, dict[str, Any]]:
        from frontier.solvers import State

        feed = self.step.adaptive_feed(
            self.states[k], ratio=RATIO, iterations=GUIDEWIRE_ITERATIONS,
            max_iterations=GUIDEWIRE_MAX_ITERATIONS, memory=self.mem,
        )  # fmt: skip
        out = self.session.run(feed)
        self.mem = [out[f"{n}_next"] for n in self.names]
        v = torch.from_numpy(out["v_next"]) if "v_next" in out else None
        dt = self.problem.dt
        self.states.append(State(torch.from_numpy(out["x_next"]), v, (k + 1) * dt, k + 1))
        return None, {"iterations": int(out["iterations"].reshape(-1)[0]),
                      "passed": bool(out["passed"].reshape(-1)[0])}  # fmt: skip

    def state(self, k: int) -> Any:
        return self.states[k]


def _onnx_runner(step: Any, problem: Any, folder: Any, threads: int, info: dict) -> _OnnxRunner:
    from frontier_deploy.compiled_step import export_adaptive_step

    root = Path(folder) if folder else Path("guidewire-speed")
    path = root / "guidewire-adaptive-step.onnx"
    t0 = time.perf_counter()
    export_adaptive_step(step, path)
    info["onnx_export_s"] = time.perf_counter() - t0
    info["onnx_mb"] = path.stat().st_size / 1e6
    return _OnnxRunner(step, problem, path, threads)


# -- as a Frontier run --------------------------------------------------------------------------


def run_task(raw: dict[str, Any], *, smoke: bool = False) -> dict[str, Any]:
    """``task: guidewire_speed``: the cases of ``raw["cases"]`` (speed, steps, device,
    threads, paths, warm_start, check) as one Frontier run; results in ``train.out_dir``."""
    import frontier

    out_dir = Path(raw.get("train", {}).get("out_dir", "runs/guidewire-speed"))
    out_dir.mkdir(parents=True, exist_ok=True)
    logging_cfg = raw.get("logging") or {}
    run = frontier.init(
        project=str(logging_cfg.get("project") or "guidewire-speed"),
        name=logging_cfg.get("run_name") or raw.get("name", "guidewire-speed"),
        config=raw,
        tags=["guidewire_speed"],
    )
    results = []
    try:
        for i, case in enumerate(raw.get("cases", [])):
            case = dict(case)
            if smoke:
                case["steps"] = min(int(case.get("steps", 10)), 10)
            device = str(case.get("device", "cpu"))
            if device.startswith("cuda") and not torch.cuda.is_available():
                results.append({"case": case, "skipped": "no CUDA device"})
                continue
            try:
                got = benchmark(
                    float(case["speed"]), int(case["steps"]),
                    paths=tuple(case.get("paths", PATHS)), check=int(case.get("check", 10)),
                    device=device, threads=int(case.get("threads", 1)),
                    warm_start=bool(case.get("warm_start", True)),
                    classical=bool(case.get("classical", True)),
                    check_every=int(case.get("check_every", 1)), onnx_dir=out_dir / f"case-{i}",
                    cuda_graphs=bool(case.get("cuda_graphs", False)),
                )  # fmt: skip
            except Exception as exc:  # a case that cannot run here does not lose the others
                results.append({"case": case, "error": f"{type(exc).__name__}: {exc}"})
                print(json.dumps(results[-1], default=_finite), flush=True)
                continue
            (out_dir / f"case-{i}.json").write_text(json.dumps(got, default=_finite))
            summary = {k: v for k, v in got.items() if k != "rows"}
            results.append({"case": case, **summary})
            flat = {
                f"speed/case{i}_{path}_{name}": value
                for path in (*PATHS, "lbfgs", "newton")
                for name, value in (got.get(path) or {}).items()
                if isinstance(value, (int, float)) and math.isfinite(float(value))
            }
            run.log(flat, step=i)
            print(json.dumps({"case": case, **summary}, default=_finite), flush=True)
    except BaseException as exc:
        run.finish("failed", error=exc)
        raise
    (out_dir / "summary.json").write_text(json.dumps(results, indent=1, default=_finite))
    run.finish()
    return {"name": raw.get("name", "guidewire-speed"), "cases": len(results),
            "out_dir": str(out_dir)}  # fmt: skip


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m frontier_nedo_surgical.speed",
                                 description=(__doc__ or "").split("\n\n")[0])  # fmt: skip
    ap.add_argument("--speed", type=float, default=0.006, help="push speed (m/s)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--check", type=int, default=10, help="steps between error checks (0: none)")
    ap.add_argument("--paths", default=",".join(PATHS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (0: all)")
    ap.add_argument("--cold", action="store_true", help="no warm start")
    ap.add_argument("--no-classical", action="store_true")
    ap.add_argument("--check-every", type=int, default=1)
    ap.add_argument("--out", default="guidewire-speed.json")
    a = ap.parse_args(argv)
    got = benchmark(
        a.speed, a.steps, paths=tuple(p for p in a.paths.split(",") if p), check=a.check,
        device=a.device, threads=a.threads, warm_start=not a.cold, classical=not a.no_classical,
        check_every=a.check_every, onnx_dir=Path(a.out).with_suffix(""),
    )  # fmt: skip
    Path(a.out).write_text(json.dumps(got, default=_finite))
    print(json.dumps({k: v for k, v in got.items() if k != "rows"}, indent=1, default=_finite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
