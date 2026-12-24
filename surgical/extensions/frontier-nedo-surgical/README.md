# Surgical simulators on the Neural Deformation Optimizer

An extension for medical-device and surgical-training simulators. It adds five problems to
the NeDO learned solver (`frontier-nedo`), a fused real-time step for soft tissue, an ONNX
export and a browser demo on WebGPU.

| Problem | What moves |
|---|---|
| `surgical/organ_probe` | A soft organ lobe (tetrahedral Neo-Hookean, 2–20 kPa) is indented and swept by a laparoscopic probe |
| `surgical/organ_grasp` | A grasper closes on the organ and retracts it |
| `surgical/vessel_wire` | A guidewire (50–200 GPa) or catheter (10–100 MPa) is pushed through a bifurcating vessel |
| `surgical/suture_close` | A running suture is pulled tight and closes a wound gap between two tissue pads |
| `surgical/guidewire_insertion` | A guidewire with bending and twist is pushed and rolled through a vessel with two bends |

Material ranges and their sources are in the docstring of `scenarios.py`. All values are SI.

## Install

This package is part of [NeDO experiments](https://github.com/DimensionLab/frontier-nedo-experiments). Follow the install
there: it brings NeDO, the SDK and this package.

Export to ONNX needs one more package:

```bash
uv pip install -e './surgical/extensions/frontier-nedo-surgical[onnx]'
```

On a Frontier server, open the project instead:
`frontier projects clone "https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=surgical"`.

## Train and evaluate

`src/frontier_nedo_surgical/configs/surgical.yaml` trains one network for all four problems
and evaluates six cases against the converged float64 step:

```bash
frontier run train --config surgical.yaml
```

## Real-time soft tissue

`realtime.FusedStep` is one implicit time step of a fixed organ mesh with all learned
iterations: closed-form gradients for every term (no autograd), the contact step bound, and
the residuals. `realtime.step` runs it as an SDK stepper and hands the step to the SDK
classical solver (`frontier.solvers.Fallback`) when the residual did not fall far enough or a
contact point ended past a surface.

```python
from frontier.solvers import Fallback, build_problem
from frontier_nedo_surgical.export import load_solver
from frontier_nedo_surgical.realtime import FusedStep, TracedRunner, step

problem = build_problem(
    "surgical/organ_probe", {"resolution": 7, "probe_force": 2.0, "dt": 1 / 60, "steps": 36}
)
fused = FusedStep.from_problem(problem, load_solver("last.pt"), iterations=5)
runner = TracedRunner(fused, problem)
state = problem.initial()
for _ in range(problem.steps):
    state, report = step(fused, problem, state, fallback=Fallback(0.25, 200), runner=runner)
```

## Guidewire with bending and twist

`surgical/guidewire_insertion` (`guidewire.py`) is a nitinol guidewire (0.36 mm, 75 GPa) with
a J tip, inserted through a sheath into a vessel with two bends, one out of the plane of the
other.

- The wire is a framed rod: one ghost vertex per segment holds the material frame. The
  energy has stretch, bending in the material frame, and twist (parallel transport).
- Two inputs drive it: insertion is the pinned offset of the hub (`pinned_offset_x`, m) and
  hub roll is `roll` (rad).
- Wall contact is the IPC log barrier on the gap between the wire surface and the lumen wall.
- Every update, learned or classical, goes through `GuidewireProblem.limit_update`. It limits
  the approach to the wall to half the gap and leaves sliding along the wall free.
- Steps are quasi-static with a kinematic predictor: the wire is advanced along the vessel
  centreline by the insertion of the step, so the error of one step does not become momentum.
- `bounded_newton` is the float64 reference and the fallback of `step_with_fallback`. It never
  takes a vertex past the wall.

Signals: tip position, wall and tip contact force, minimum gap, tip twist, hub roll, largest
curvature and insertion depth.

```python
from frontier.solvers import build_problem
from frontier_nedo_surgical.guidewire import step_with_fallback
from frontier_nedo_surgical.learned import (
    GUIDEWIRE_ITERATIONS, GUIDEWIRE_MAX_ITERATIONS, guidewire_solver,
)

solver = guidewire_solver()
problem = build_problem("surgical/guidewire_insertion", {"speed": 0.006, "roll_rate": 2.0, "steps": 600})
state = problem.initial()
for _ in range(problem.steps):
    state, report = step_with_fallback(
        solver, problem, state, iterations=GUIDEWIRE_ITERATIONS,
        max_iterations=GUIDEWIRE_MAX_ITERATIONS, precise=True,
    )
```

The push speed is drawn log-uniform from 5-50 mm/s in training. The hub stops at
`max_insertion` (default 70 mm, where the tip nears the end of the vessel) and holds there
while the roll goes on, so an insertion of any length stays inside the vessel: 600 steps at
6 mm/s reach 59 mm, at 20 mm/s the hub stops at step 216, at 50 mm/s at step 90.

`step_with_fallback` judges a learned step by force balance (`frontier.solvers.Acceptance`,
ratio 0.05: the residual against the larger of the step's start residual, its load and the
float32 rounding floor). With `max_iterations` the learned updates are adaptive: at least
`iterations`, then until the step passes. `precise=True` keeps the state in float64. Only
a step that still does not pass goes to `bounded_newton`.

`guidewire_solver()` is the trained model shipped with the extension
(`models/guidewire.pt`, weights and a card, loaded without pickle): a pooled NeDO network
(width 89) trained on the energy alone, fine-tuned on full 90-step insertions at 20
iterations, then on insertions of 60-600 steps at 5-50 mm/s, 30 % of them held from a
random time (`configs/surgical-guidewire-long.yaml`, 140 minutes on one RTX 2000 Ada). No data was used. `shipped_card()` gives its lineage, settings
and held-out results.

### Long insertions, learned updates only

The example's vessel (two bends), hub roll 2 rad/s. Learned updates only, never the
fallback: at least 20, then until force balance at 0.05 passes, at most 300
(`GUIDEWIRE_MAX_ITERATIONS`), float64 state. Error: the largest vertex distance to the
float64 `bounded_newton` step from the same state, every 10th step.

| Push | Steps | Steps that passed | Iterations p50 / p90 / max | Error p50 / p90 / max (mm) |
|---|---|---|---|---|
| 5 mm/s | 600 | 100 % | 28 / 53 / 180 | 0.042 / 0.163 / 0.228 |
| 6 mm/s | 600 | 100 % | 20 / 50 / 139 | 0.125 / 0.253 / 0.423 |
| 10 mm/s | 426 (to 70 mm) | 100 % | 20 / 37 / 69 | 0.186 / 0.414 / 0.488 |
| 20 mm/s | 600 (held from 216) | 100 % | 63 / 89 / 226 | 0.034 / 0.336 / 0.468 |
| 50 mm/s | 600 (held from 90) | 100 % | 73 / 92 / 121 | 0.028 / 0.066 / 0.328 |

The 180 iterations at 5 mm/s are the first step, where the solver memory is empty; the 226
at 20 mm/s are the step where the push stops.

Exported (`step.onnx`, 20 iterations, from the training run's model package): the step
matches PyTorch to 9e-7 m per step and the 20-step rollout to 5.5e-6 m. The exported step runs a fixed number of iterations;
`frontier_deploy.compiled_step.export_adaptive_step` exports the adaptive step (an ONNX
`Loop` that ends at acceptance) instead.

### The compiled step

The deployed step goes through `frontier_deploy.compiled_step.CompiledStep`: the step is
traced once and compiled with TorchInductor, so one learned iteration is one call. Two
guidewire choices sit on top of it:

- warm start: each step starts from the last state plus the last step's displacement
  (through the update limit) instead of the inertial predictor. Iterations at 50 mm/s
  drop from 63 to 20 at p50 and the error falls, because the step starts closer to the
  solution. The acceptance scale is still the residual at the predictor.
- windowed contact: the lumen barrier searches 32 of the 117 centreline segments around
  the segment found at the step's start (`contact_window`, `GUIDEWIRE_CONTACT_WINDOW`), not
  all of them. A window equals the full search here (`tests/test_fast_step.py`).

`python -m frontier_nedo_surgical.speed` times the compiled step on your own machine and checks it
against the float64 `bounded_newton` reference every 50 steps. The first step is slow: it
compiles. On a GPU, `cuda_graphs=True` with `check_every=20` avoids starting many small kernels.

## Browser demo (WebGPU)

```bash
python -m frontier_nedo_surgical.export --checkpoint last.pt --out web/model
python -m http.server 8000 --directory web    # then open http://localhost:8000
```

`web/index.html` loads `model/organ.onnx` with onnxruntime-web (WebGPU, wasm as fallback)
and draws the organ and the probe with three.js. One `session.run` is one time step. Tick
the box to move the probe with the mouse. `?bench=120` times 120 steps before animating;
`?ep=wasm` forces the CPU runtime.

## Accuracy

Distance to the float64 reference trajectory, on learned updates alone:

| Case | Steps | Largest | 90 % of steps below |
|---|---|---|---|
| Organ probe, 10 mm press and 10 mm sweep | 300 | 0.41 mm | 0.084 mm |
| Guidewire through two bends | 600 | 0.14 mm | 0.043 mm |

`organ-probe-realtime` stops after 5 updates per step so that a small organ (215 vertices) can keep
up with a display. That is a picture of the motion and not a converged result: it is about 4 mm
from the converged step at the median. Use `organ-probe` for forces and positions.

## Limits

- The organ probe and `guidewire_insertion` have shipped models (`guidewire_solver()`). `vessel_wire` has none
  and needs the SDK fallback or the classical solver.
- The fused real-time step supports the organ problems with a fixed mesh: stable Neo-Hookean
  solid, zero-length anchor springs, capsule and plane contacts, and one set of triangle
  surface samples. Other terms raise `ValueError`.
- Contact is a penalty on points: mesh vertices and samples on the surface triangles.
  "Zero penetrations" means no such point is past an instrument or wall surface. Between
  samples the probe capsule can still overlap the triangulated surface: up to 0.95 mm in the
  real-time case (resolution 7, 3 samples per triangle edge), 0.16 mm at resolution 9 and 0
  with 4 samples per edge (`surface_samples: 4`, which costs more per step). In the film case
  (resolution 9, 3 samples, 300 steps of 1/360 s with a 10 mm indentation and a 10 mm sweep)
  it reaches 0.51 mm, in the learned solution and in the float64 reference alike. A claim of
  "penetration-free" covers the checked points, not the surface between them.
- The shipped guidewire model is validated on `guidewire_insertion` with the example's vessel
  at 5-50 mm/s for up to 600 steps, learned updates only (adaptive, 20 to 300 iterations,
  float64 state, force balance at 0.05): every step passed, error max 0.49 mm. Other vessels
  were checked on 90-step insertions only (the 12-case benchmark). Keep `step_with_fallback`
  for other scenes; the fallback and the adaptive iterations run in Python only.
- The browser demo needs WebGPU (Chrome, Edge, Safari 26). It has no classical fallback.
- Reference uncertainty: the float64 reference takes damped Newton steps after L-BFGS and
  reports the length of one undamped step. For the soft organ this is below 1e-6 m; for the
  stiff wire it is millimetres.

## Test

```bash
python -m pytest tests
```

Licence: Apache-2.0.
