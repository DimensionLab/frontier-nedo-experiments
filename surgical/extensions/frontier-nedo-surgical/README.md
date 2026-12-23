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

This package is the own code of the **NeDO surgical example** project in
[frontier-nedo-experiments](https://github.com/DimensionLab/frontier-nedo-experiments/tree/main/surgical).
The simplest start is the project: `frontier projects clone "https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=surgical"`.
To install the package alone:

Into the Python environment of a Frontier runtime that has `frontier-nedo`:

```bash
pip install "git+https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=surgical/extensions/frontier-nedo-surgical"
pip install "frontier-nedo-surgical[onnx] @ git+https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=surgical/extensions/frontier-nedo-surgical"  # ONNX export
```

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
random time (`configs/surgical-guidewire-long.yaml`, a Frontier cloud run on one RTX 2000
Ada, 140 minutes, 0.63 USD). No data was used. `shipped_card()` gives its lineage, settings
and held-out results.

### Long insertions, learned updates only

The example's vessel (two bends), hub roll 2 rad/s. Learned updates only, never the
fallback: at least 20, then until force balance at 0.05 passes, at most 300
(`GUIDEWIRE_MAX_ITERATIONS`), float64 state. Error: the largest vertex distance to the
float64 `bounded_newton` step from the same state, every 10th step. CPU time is one thread
on a Mac with a load average above 100 from other work, so times are inflated.

| Push | Steps | Steps that passed | Iterations p50 / p90 / max | Error p50 / p90 / max (mm) | Learned ms p50 / p90 | L-BFGS ms p50 |
|---|---|---|---|---|---|---|
| 5 mm/s | 600 | 100 % | 28 / 53 / 180 | 0.042 / 0.163 / 0.228 | 114 / 234 | 424 |
| 6 mm/s | 600 | 100 % | 20 / 50 / 139 | 0.125 / 0.253 / 0.423 | 95 / 218 | 172 |
| 10 mm/s | 426 (to 70 mm) | 100 % | 20 / 37 / 69 | 0.186 / 0.414 / 0.488 | 95 / 158 | 48 |
| 20 mm/s | 600 (held from 216) | 100 % | 63 / 89 / 226 | 0.034 / 0.336 / 0.468 | 269 / 387 | 465 |
| 50 mm/s | 600 (held from 90) | 100 % | 73 / 92 / 121 | 0.028 / 0.066 / 0.328 | 305 / 398 | 486 |

"L-BFGS" is the SDK `minimise` in float64 from the step's start to the same tolerance.
The 180 iterations at 5 mm/s are the first step, where the solver memory is empty; the 226
at 20 mm/s are the step where the push stops.

The model shipped before this one, with the same acceptance and at most 60 iterations,
passed 91 % of the 600 steps at 6 mm/s (error p90 0.45 mm); with 20 iterations it passed
62 % at 6 mm/s, 28 % at 5 mm/s and 15 % at 50 mm/s. The film that ran it with the relative
test and the Newton fallback fell back on 94 % of its steps.

On that model's own benchmark (12 held-out 90-step insertions at 30-50 mm/s, 1,080 steps,
same stepper) both pass every step; error p50 / p90 / max 0.078 / 0.218 / 0.371 mm against
0.080 / 0.158 / 0.551 mm before. The long fine-tune costs 0.06 mm at p90 there and lowers
the maximum.

Exported (`step.onnx`, 20 iterations, from the training run's model package): the step
matches PyTorch to 9e-7 m per step and the 20-step rollout to 5.5e-6 m; 51 ms per step on
the cloud machine's CPU. The exported step runs a fixed number of iterations;
`frontier_deploy.compiled_step.export_adaptive_step` exports the adaptive step (an ONNX
`Loop` that ends at acceptance) instead.

### Step speed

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

`python -m frontier_nedo_surgical.speed` (or the project's `speed-guidewire` run) times
every path on one insertion and checks it against the float64 `bounded_newton` reference
every 50 steps. 600 steps, float64 state, force balance at 0.05, 20 to 300 iterations, no
fallback. One CPU thread on a shared Apple M-series Mac (other jobs running, so times vary
by about a third between runs):

| push | compiled ms p50 / p90 | over 16.7 ms | iterations p50 / max | pass | error p90 / max (mm) | eager ms p50 | L-BFGS ms p50 | Newton ms p50 |
|---|---|---|---|---|---|---|---|---|
| 5 mm/s | 13.6 / 16.1 | 7.5 % | 20 / 173 | 100 % | 0.008 / 0.010 | 188 | 592 | 521 |
| 6 mm/s | 11.6 / 13.5 | 2.8 % | 20 / 146 | 100 % | 0.011 / 0.016 | 130 | 229 | 502 |
| 20 mm/s | 10.3 / 11.4 | 0.8 % | 20 / 300 | 99.8 % | 0.010 / 0.033 | 333 | 601 | 474 |
| 50 mm/s | 12.0 / 13.9 | 1.8 % | 20 / 131 | 100 % | 0.023 / 0.072 | 407 | 690 | 497 |

The compiled step takes 0.5 to 0.7 ms per iteration against 5.5 to 6.6 ms eager (an earlier
run of the same table, with the machine busier, gave 14.7 to 17.1 ms at p50). The outliers
are the first step (empty solver memory, about 150 iterations) and the hub's stop: one
step at 20 mm/s ran to the cap and did not pass, and its error stayed at 0.03 mm. All eight
threads are slower than one (150 ms p50) because the problem is too small to split. The
eager column uses `solve()` without warm start, which is also why its error is larger
(0.2 to 0.4 mm at p90).

On a GPU (RTX 2000 Ada, Frontier cloud), the step is recorded as a CUDA graph
(`cuda_graphs=True`, `check_every=20`):

| push | ms p50 / p90 | over 16.7 ms | pass | error p90 / max (mm) |
|---|---|---|---|---|
| 5 mm/s | 9.9 / 11.0 | 4.0 % | 100 % | 0.010 / 0.018 |
| 6 mm/s | 10.0 / 11.3 | 2.7 % | 100 % | 0.013 / 0.016 |
| 20 mm/s | 9.9 / 12.0 | 8.7 % | 99.8 % | 0.010 / 0.012 |
| 50 mm/s | 9.8 / 12.6 | 9.8 % | 100 % | 0.023 / 0.064 |

Without CUDA graphs the same GPU takes 18.5 to 20.6 ms: about 1 ms per iteration, bound by
kernel launches. Inside a graph an iteration takes 0.37 ms. `check_every=10` at 6 mm/s gives
10.0 / 10.9 ms with 0.7 % of steps over 16.7 ms.

### Earlier measurements (90-step insertions)

Held out: 12 full insertions (1,080 steps) not seen in training, rolled out freely at 20
iterations with no fallback and the relative test, measured against the float64
`bounded_newton` step, for the model shipped before the long fine-tune:

| | that model | previous model (fine-tuned at 10 iterations) |
|---|---|---|
| residual ratio p50 / p90 / max | 0.0014 / 0.0025 / 0.020 | 0.0065 / 0.185 / 2.7 |
| steps above ratio 1e-2 | 1 of 1,080 | 468 of 1,080 |
| error p50 / p90 / max (mm) | 0.078 / 0.165 / 0.45 | 0.42 / 1.32 / 7.7 |
| fallbacks in `step_with_fallback` (ratio 0.05) | 0 | 164 |

Time per step on the full insertion, teacher-forced, CPU time on one thread (median):

| | iterations to ratio 1e-2 | ms to ratio 1e-2 | ms for 20 iterations |
|---|---|---|---|
| Learned step, PyTorch eager | 6 | 28 | – |
| Learned step, ONNX Runtime (`step.onnx`) | – | – | 66–74 |
| L-BFGS, float64 | 24 evaluations | 46 | – |
| `bounded_newton`, float64 | 6 | 931 | – |

## Browser demo (WebGPU)

```bash
python -m frontier_nedo_surgical.export --checkpoint last.pt --out web/model
python -m http.server 8000 --directory web    # then open http://localhost:8000
```

`web/index.html` loads `model/organ.onnx` with onnxruntime-web (WebGPU, wasm as fallback)
and draws the organ and the probe with three.js. One `session.run` is one time step. Tick
the box to move the probe with the mouse. `?bench=120` times 120 steps before animating;
`?ep=wasm` forces the CPU runtime.

## Results

Measured on an Apple-silicon Mac (10 cores) that other jobs kept at a load average of
130–400, so wall times are inflated. CPU times are `time.process_time()` on one thread.
The network is the PR #141 checkpoint (`ls-medical-2`, 22,500 steps, width 96), which this
package loads unchanged; weights are not in the repository.

**Fused step is exact.** Closed-form gradient vs autograd: relative error 8e-7. Fused step vs
the SDK `solve` step: largest vertex difference 5e-8 m. ONNX vs PyTorch: 1e-8 m.

**CPU, organ probe, 5 learned iterations, ms per step (one thread):**

| Vertices | SDK `solve` | Fused, eager | Fused, traced | ONNX Runtime CPU | Fused on MPS |
|---|---|---|---|---|---|
| 215 (resolution 7) | 19.0 | 11.4–13.4 | 9.7 | 18.5 | 13.4 |
| 437 (resolution 9) | 26.8 | 19–21 | 18.0 | 31 | 15.8 |

With 10 iterations: 20.0 ms (215 vertices) and 36 ms (437 vertices), fused eager.
`torch.compile` does not run on this machine (the inductor library cannot load `libc++`).

**Real-time case: `organ-probe-realtime`** (215 vertices, 696 tetrahedra, dt = 1/60 s, 36
steps = 0.6 s of probe motion, 5 iterations, traced, probe_force 2.0 N, `verify_case` with the
converged float64 step as the reference):

| | `Fallback(0.25, 200)` | `Fallback(0.1, 200)` | SDK L-BFGS, 5 iterations |
|---|---|---|---|
| CPU ms/step, median (p90), one thread | **10.3 (14.2)** | 22.4 (26.6) | – |
| Budget at 60 Hz | 16.7 | 16.7 | |
| Steps that fell back | 0 % | 94 % | |
| Residual ratio p50 (p99) | 0.147 (0.212) | 0.140 (0.245) | 0.286 (0.426) |
| Contact points past a surface | **0** | 0 | – |
| Smallest probe distance (contact vertices and surface samples) | **+0.525 mm** | +0.525 mm | |
| Smallest distance over all contacts | 0 (organ resting on its wall) | 0 | **−0.256 mm** |
| RMS position error vs converged step, p50 | 3.8 mm | 3.7 mm | 5.5 mm |
| Wall ms/step, median (load 270–400) | 85 | 205 | |

So the 215-vertex organ runs at 60 Hz on one CPU thread, with no contact point past any
surface, and the learned solver does it without the fallback. The fallback rule
(`ratio > 0.25` or a contact point past a surface) is the safety net: it never had to act
here. At `Fallback(0.1)` it acts on almost every step, because 5 learned iterations reduce the
residual by about 7× and not 10×, and the step is no longer real time. The classical solver
with the same 5 iterations penetrates the wall by 0.26 mm. dt = 1/120 s (8.3 ms budget) is
not met on one thread: 9.7 ms per step for the traced learned step alone.

Five iterations leave a few millimetres of difference from the converged implicit step
(the probe indents 10 mm and sweeps 10 mm through 5 kPa tissue). It is a visual-rate
simulation, not a converged one; use `organ-probe` (10 iterations, fallback 0.05) for accurate forces.

**Penetration and the probe contact stiffness.** With the PR #141 default (contact stiffness
designed for 0.5 N) the converged reference itself ends 0.117 mm inside the probe and the
learned step 0.317 mm. The probe and its surface samples now take their own design force,
`probe_force`. At 2.0 N the smallest contact distance over the 72-step rollout is +0.405 mm
(reference) and +0.257 mm (learned, 5 iterations, no fallback), surface penetration 0.16 mm,
contact force 1.49 N, residual ratio 0.118. The eval config and the browser export use 2.0 N.

**Browser (WebGPU), Chromium, 300 steps back to back:**

| Vertices | Median ms/step | p90 | Steps/s | Smallest contact distance |
|---|---|---|---|---|
| 215 | 57.5 | 67.5 | 16.8 | +0.280 mm |
| 437 | 60.2 | 70.5 | 16.1 | +0.243 mm |

The time does not depend on the mesh size: onnxruntime-web dispatches each of ~1,870 graph
nodes as its own compute pass, so the step is bound by dispatch overhead. The wasm runtime
takes 61 ms. The browser has no fallback; the distance stays positive because of the contact
step bound.

**Guidewire (`surgical/vessel_wire`, guidewire, 120 steps, 10 iterations).** Not fixed. The
checkpoint does not reduce the residual on the wire over a full insertion (median ratio
≈ 1.0); the SDK L-BFGS baseline with the same budget reaches 0.12–0.19. Variants measured:

| Variant | Residual ratio p50 | Baseline p50 | RMS error vs reference (mm) | Contact points past the wall (sum over steps, all < 1 nm deep) |
|---|---|---|---|---|
| Physical mass | 0.974 | 0.123 | 8.2 | 231 |
| `mass_scale` 1000 (quasi-static) | 1.009 | 0.164 | 6.2 | 267 |
| `mass_scale` 1000, contact step bound `GAMMA` 0.5 instead of 0.9 | 1.000 | 0.192 | 5.9 | 0 |
| `mass_scale` 100 | 1.000 | 0.133 | 8.1 | 417 |
| `mass_scale` 1000 + wall samples on segments | 1.000 | 0.145 | 5.9 | 0 |

`mass_scale` divides the 1e8 stiffness-to-mass ratio of a nitinol wire; over the first 12
steps it brings the learned ratio to 0.078, but later in the insertion, with the wire bent
against the wall, the network stops making progress. The Newton reference on the wire is
also uncertain (the median undamped Newton step is up to 8 mm long, the largest 23 mm), so the RMS errors are
upper bounds. A tighter contact bound or segment wall samples remove penetrating steps but
not the stall. A history longer than 1 and a bending curriculum need retraining, which is
GPU work and was not done here.

**Guidewire with bending and twist (`surgical/guidewire_insertion`).** 83 unknowns (41
centreline vertices, 40 frame vertices). The case is two bends (20 mm and 15 mm radius),
lumen radius 2 mm, J tip 0.6 rad, insertion 40 mm/s, hub roll 2 rad/s, 90 steps of 1/60 s.

The network is the PR #141 checkpoint, fine-tuned on this problem on the energy alone in two
CPU runs of 3,000 and 2,500 steps. The table compares 10 learned iterations, with a fallback of
up to 8 `bounded_newton` iterations when the residual ratio stays above 0.05, against the
float64 `bounded_newton` step from the same state and against an independent reference
rollout. "L-BFGS" is the SDK baseline with the same 10 iterations.

| | Learned + fallback | L-BFGS | Reference |
|---|---|---|---|
| Tip error per step, p50 / p90 / max (mm) | 0.46 / 0.85 / 1.93 | 0.88 / 1.13 / 1.34 | — |
| Tip distance from the reference rollout, p50 / max (mm) | 5.3 / 14.4 | — | — |
| Wall force p50 / p90 (N) | 6.5 / 37.4 | 5.4 / 35.4 | 5.9 / 36.3 |
| Wall force relative error | 0.18 | — | — |
| Smallest wall gap over the run (mm) | −3e-8 (float32 round-off) | −0.038 | +0.021 (rollout) |
| Iterations per step | 10 + 4.7 Newton (mean) | 10 | 8–15 Newton |
| Steps that fall back | 60 % | — | — |

- The learned step alone does not solve the problem. Without the fallback its median
  residual ratio over 20 steps is 0.89, and no step is below 0.05. The fallback carries the
  accuracy; the learned step is a predictor.
- Contact holds. The learned path never ends past the wall by more than float32 round-off,
  and neither does the reference. L-BFGS without the update limit crosses it by 38 µm.
- The wire drifts away from the reference rollout as soon as it reaches the first bend (step
  ~40). From then on the one-step reference starts from a jammed state with 30–40 N on the
  wall and often reaches its 60-iteration cap, so the per-step errors after that point are
  approximate. Along its own path the reference converges in 8–15 iterations to a residual
  below 1e-7.
- A small residual ratio does not mean a small error. In the soft bending and sliding modes a
  ratio of 0.01 can still leave 0.4 mm at the tip.

Time per step, CPU time on one thread on a machine with a load average of about 250:

| | ms per step, p50 / p90 |
|---|---|
| Learned step, PyTorch eager | 73 / 119 |
| Learned step + fallback, PyTorch eager | 76 / 123 |
| Learned step, ONNX Runtime CPU (`step.onnx`) | 33.5 / 37.8 |
| `bounded_newton`, float64 | 2,520 / 3,790 |

The ONNX step matches the PyTorch step to 3.6e-7 m over 20 steps. At 33.5 ms it runs at
30 Hz, not 60 Hz. The graph has 12,588 nodes for 83 unknowns: unrolling 10 iterations of the
network and the contact limit sets the time, not the mesh. A browser version on
onnxruntime-web would be bound by per-node dispatch (the organ graph, about 1,900 nodes,
already takes ~60 ms), so there is no WebGPU demo for the guidewire. The exported fallback
(`refine.onnx`, 8 Barzilai-Borwein iterations) is too weak for this wire: 17 of 20 steps fall
back and the path ends 9.3 mm from the Python one. See "Step speed" above for the compiled
step.

**Guidewire: reconditioning the energy.** Measured on main after PR #172, where the scene no
longer jams (wall forces stay below 0.5 N).

- Started from the reference's own states, the learned step alone (no fallback, 10
  iterations) converges: median residual ratio 0.014, 89 of 90 steps below 0.05. The #172
  fallback rate came from the learned path drifting, not from steps that fail.
- A ratio of 0.014 still leaves about 0.3 mm at the tip. Sliding along the vessel has no
  elastic stiffness, only the inertia term (0.02 EI / l^3, against 8–47 EI / l^3 for the
  rod's own modes), so a large error there makes a small residual. Over a free rollout these
  errors add up.
- `contact: cubic` (Ando's cubic barrier, stiffness from inertia plus the rod's stiffness,
  width twice the wire radius) keeps the path within 0.3 mm of the log barrier and cuts the
  worst Newton step from 39 to 15 iterations; the float64 reference costs 3.7 s per step
  instead of 12.2 s.
- A larger inertia term (mass ratio 1) conditions better but moves the tip by 0.5–1.5 mm from
  the quasi-static path, so it is not used.

Free rollout of the learned step alone (10 iterations) against the reference rollout:

| Network, barrier | Ratio p50 / p90 / max | Steps below 0.05 | Tip error p50 / max (mm) |
|---|---|---|---|
| #172 network, log | 0.090 / 0.69 / 1.22 | — | 5.7 / 29 |
| #172 network, cubic | 0.032 / 0.098 / 0.15 | 63 % | 2.5 / 12.6 |
| fine-tuned on cubic (2,250 CPU steps), cubic | 0.041 / 0.081 / 0.13 | 66 % | 3.6 / 14.6 |
| fine-tuned on cubic, 5 iterations, cubic | 0.091 / 0.15 / 0.46 | 16 % | 7.7 / 18.6 |

The barrier, not the CPU fine-tune, gives the gain. The learned path still drifts by
millimetres: the guidewire needs a solver that resolves the sliding mode (a coarse space
along the wire, or training that weights the error, not the residual) before it can run
without the fallback.

ONNX Runtime, one thread, CPU time: 10 iterations 30.4 ms (12,588 nodes), 5 iterations
16.9 ms p50 / 19.4 ms p90 (6,737 nodes). Five iterations meet 60 Hz on the median, but their
accuracy does not hold (last row of the table).

## Limits

- The four problems run on CPU; the trained network is the one from PR #141. The organ probe and
  `guidewire_insertion` have shipped models (`guidewire_solver()`). `vessel_wire` has none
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
- Real time is measured on one loaded Mac. On an idle machine wall time should come close to
  the CPU times in the table, but that was not measured.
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
