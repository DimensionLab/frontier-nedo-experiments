# Airbag deployment and occupant contact for Frontier

Driver airbag problems for the Neural Deformation Optimizer
([`frontier-nedo`](https://github.com/DimensionLab/frontier-nedo)): a folded cushion
inflates from a pyrotechnic inflator, vents, and loads a soft-tissue head and thorax in a
frontal crash. A learned solver trained on these problems is a design-screening tool: change
the cushion, fabric, inflator, vents or seating position and read off pressure, volume,
contact forces and head motion in seconds instead of hours.

## Install

This package is the own code of the **NeDO airbag example** project in
[frontier-nedo-experiments](https://github.com/DimensionLab/frontier-nedo-experiments/tree/main/airbag).
The simplest start is the project: `frontier projects clone "https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=airbag"`.
To install the package alone:

In Frontier: **Resources → Extensions → Community extensions → Airbag deployment and
occupant contact → Install**, or paste this repository's link into **Install from GitHub**.
From a shell, into the Python environment of a Frontier runtime:

```bash
pip install "git+https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=airbag/extensions/frontier-nedo-airbag"
```

It needs `frontier-nedo` and the Frontier SDK (`frontier.solvers`), which every Frontier
runtime has.

The seated occupant dummy (`airbag/dummy`) and its model need the `occupant` extra (NVIDIA
Newton for the articulation, trimesh for the scene meshes), which Frontier runtimes do not
include:

```bash
pip install 'frontier-nedo-airbag[occupant]'
```

## Problems

| Name | What happens | Steps (0.5 ms) |
|---|---|---|
| `airbag/inflation` | The folded cushion inflates on the bench: fill curve, vents, no occupant | 100 |
| `airbag/deploy` | A folded cushion inflates in a frontal crash and loads the head and thorax | 140 |
| `airbag/occupant` | The head and thorax load an inflated, venting cushion: contact from the first step | 80 |
| `airbag/out_of_position` | The occupant is 100 to 180 mm from the module when the folded cushion fires | 100 |
| `airbag/dummy` | A belted, seated occupant dummy rides a frontal crash pulse into the deploying cushion (cover opening prescribed, the cushion solved from ignition) | 220 |

Training samples every parameter in a range; evaluation and inference pass fixed values
(`params`). `frontier_nedo_airbag.Setup` lists every parameter with its unit, and
`build(Setup(...))` makes a problem directly.

## What is modelled

Vehicle frame, SI units: metres, seconds, kilograms, pascals; `x` forward toward the wheel,
`z` up. Outputs use the units in their names (`pressure_kpa`, `head_force_n`, `volume_l`).

| Part | Model | Nominal values (training range) |
|---|---|---|
| Cushion | Two circular panels stitched at the rim, stable Neo-Hookean membrane, hinge bending near zero. Rear panel centre fixed to the hub (60 mm). Starts accordion-folded across one axis (creases on mesh lines, so the fold is unstrained), flat-packed, or inflated. | radius 0.33 m (0.30–0.36), `E t` 5e4 N/m (2e4–8e4), 0.2 kg/m² (0.17–0.25), folded to 60 % of its width (50–75 %) |
| Gas | One uniform pressure, ideal gas at one effective temperature. Inflator fill curve: smoothstep of the gas mass over the fill time. Two vents, isentropic orifice flow, choked above p/p_amb = 1.89, explicit per step. | 50 g (35–65) over 30 ms (20–40), 600 K (450–750), R = 297 J/(kg K), vents 2 × 35 mm (20–45), C_d 0.65 |
| Head | Tetrahedral ellipsoid, soft tissue over a 5 MPa core (inner 75 % of the radius); neck: axial springs from the core to a pivot on the torso, 2e5 N/m in total, no flexion stiffness | 100 × 78 × 115 mm, 4.5 kg, tissue shear modulus 8 kPa (2–20), Poisson ratio 0.476 |
| Thorax | Tetrahedral ellipsoid; the inner 70 % follows the belted chest motion, the soft tissue around it is free | 110 × 170 × 220 mm |
| Crash | Half-sine pulse as a forward pseudo-force on every mass; belted chest: free-flight motion saturated at the chest excursion | 15.6 m/s (11–17), 35 g (25–45), fired 15 ms after impact (10–25), excursion 140 mm (80–200) |
| Wheel | Hub box 150 × 150 × 60 mm and a rim of 10 capsules (radius 190 mm, tube 14 mm), rigid | column angle 22° (15–30) |
| Contact | Self contact and cushion–head–thorax (vertex–triangle, cubic penalty, radius 6 mm), every free surface vertex against the wheel, lagged Coulomb friction | k = 5e6 J/m³, friction 0.4 (0.2–0.6) |

Signals per step: `pressure_kpa` (gauge), `volume_l`, `gas_mass_g`, `deploy_depth_mm`
(front panel centre from the hub), `head_force_n` and `torso_force_n` (cushion contact),
`head_accel_g` (resultant of contact, wheel and neck forces over 4.5 kg),
`head_excursion_mm`, `head_hub_clearance_mm`, `crash_accel_g`. Fields per vertex: contact
force (N), membrane energy density and stretch, fabric tension proxy (N/m), tissue strain
energy density, von Mises stress, volume ratio and largest principal stretch.
`frontier_nedo_airbag.screening` turns signals into screening values (peaks and their
times, smallest head-to-hub clearance, bottoming out).

### The seated occupant dummy (`airbag/dummy`)

`occupant:` takes an articulation (URDF, MJCF or USD) or a scene file; the default is the
shipped scene `assets/driver_seat.yaml` (seat, floor, toe pan, knee bolster, steering rim)
with the seated occupant dummy (generic 50th-percentile male) in `assets/dummy/`: 13 rigid
links, 78 kg, 12 revolute joints, a sternum on a spring and damper, collision capsules, a
URDF, a joint sidecar and the same articulation as OpenUSD (`dummy.usdc`). Its README lists
the masses, stiffnesses and their sources. The scene loads with `frontier_nedo.scene.load`
and needs the `occupant` extra (`frontier-nedo[articulated]`, NVIDIA Newton). Beside it,
`assets/driver_seat.airbag.yaml` holds what only the airbag problem reads: the steering
wheel, the belts, the hands, and which links each padded surface pushes with which
stiffness. Another articulation reads its `joints.yaml` and `occupant.yaml` from beside it;
another scene file needs its `<stem>.airbag.yaml`.

Links and joints come from `frontier_nedo.joints`: each link is a six-vertex frame that
carries its mass, centre of mass and inertia, held rigid by `RigidFrames` (tuned to
`rigid.frequency_hz` in `occupant.yaml`), so the network sees frame vertices as it sees
cushion vertices; joints are `LinearTies` plus `JointTerms` (spring, damping, limit
barriers). The airbag extension adds the neck's softer extension and cubic stiffening
(`JointStiffening`), the chest and the belts. The crash pulse acts on every mass; nothing in
the occupant's motion is prescribed. The scene's boxes (seat pan and back, floor, toe pan,
knee bolster) push on the capsules of the links each one lists; a three-point belt
(shoulder belt with a load limiter, lap belt) runs through landmarks on the dummy; the hands
hold the rim with a capped spring.

The airbag module is a second articulation in the scene (`assets/module/module.urdf`): a
fixed can and a cover of two flaps on hinges, joined by a tear seam. The module is recessed
in the wheel: its cover lies on the hub and the retainer plate one can depth behind it.
With `start: cover_open` (the default) the cover's opening motion is prescribed and the
cushion is solved from ignition. The module is closed until the inflator fires
(`fire_time`, 15 ms nominal); the drawn flaps then swing open on their hinges over
`cover_time` (3 ms) to lie flat against the trim, and the drawn cushion moves from its pack
in the can to the solved positions (prescribed motion, used only in renders and the live
view). In the solve:

- the cushion starts accordion-folded just in front of the cover's plane, its centre held
  on a plate in the can's mouth;
- the flaps stand open from the start, as fixed obstacles;
- the inflator's gas enters the cushion at ignition.

The occupant is solved from crash start throughout. `start: stowed` simulates the opening
itself and `start: folded` keeps the accordion fold on the hub; see Limits.
The dummy settles in the seat under gravity before the first step.

Signals add `head_accel_g`, `pelvis_accel_g` (inertial frame), `chest_deflection_mm`,
`neck_axial_force_n`, `neck_flexion_moment_nm`, `<belt>_belt_force_n`, `head_rim_force_n`
(the steering rim's spring force on the head) and `head_rim_contact` (1 while that force
is above 50 N). `head_accel_g` is the head's resultant from every load on it (cushion, rim,
neck and the other joints), not from the cushion alone.
`frontier_nedo_airbag.dummy.injury_summary` gives peaks, HIC15, the head's first cushion
contact and the rim contact (`head_rim_contact`, `head_rim_peak_n`, `head_rim_contact_ms`).
The Newton reference reuses a factorised tangent as a preconditioner across steps
(`ReusedTangent`). The folded cushion (one fold direction) is wider than a real module and
would overlap the forearms on the rim, so the shipped dummy's forearms are left out of
cushion contact (`contact.cushion_exclude` in `occupant.yaml`).

## Limits

- Not a certified occupant model and not correlated to physical tests.
- Uniform pressure: no gas jet, no gas dynamics, no fabric leakage, one effective gas
  temperature; vent flow is explicit per step.
- One fold direction (accordion across the panel); production fold patterns also fold the
  other way and tuck the rim. The folded start stores about 20 J of membrane energy from the
  panel cone slope. The inflated start (`airbag/occupant`) maps the panels onto caps, which
  compresses them around the circumference (real fabric wrinkles there).
- In the problems other than `airbag/dummy`: two ellipsoids for the occupant, a neck
  without flexion stiffness or damping, a prescribed belted chest, no seat, arms or legs.
  Head acceleration is dominated by the neck when the chest stops; it is not an injury
  criterion.
- `airbag/dummy`: rigid links, joint stiffnesses chosen rather than fitted to a test
  device, a one-node chest, no seat-foam or belt webbing mesh. Its injury values are
  screening values for comparing designs, not certification numbers.
- `airbag/dummy`, cover opening: the default start prescribes it (see above).
  `start: stowed` simulates it: the cushion is gathered into the can behind the closed
  cover, a tear seam joins the flaps, and the gas tears the seam and swings the flaps open.
  Its float64 Newton reference stalls as the cover opens and the pack begins to unfurl:
  - **Where it stalls.** With 16 cells the steps converge to 17.5 ms (29 iterations), 2.5 ms
    after ignition. At 18.0 ms and 18.5 ms they hit the 60-iteration cap with residual ratios
    of 7e-3 and 2e-2, at 17 to 25 minutes per step on a CPU. The cover is then 3 to 7 degrees
    open, the volume is 1.3 to 1.6 l and the pressure 18 to 32 kPa.
  - **With 8 cells.** The run converges to 18.0 ms and then stalls the same way from 18.5 ms.
  - **What was tried.**
    - Woven fabric whose fibres carry tension only, with a C1 slack transition over 2 %
      strain (`FabricAnisotropic(transition=...)`).
    - A tear seam whose force rises and falls smoothly to zero at release.
    - A spring holding the pack until ignition, against the crash pulse folding it through
      itself.
    - A deeper rest shape, so that the gathered panels start outside the contact radius.
    - Rest exclusion for pairs closer than 40 mm at rest.
    - 8 and 16 cells.

  The likely causes still open are the gas on a volume growing several-fold per step and the
  many gathered layers coming into contact at once.
- `airbag/dummy`, head on the steering rim. The nominal case (cells 16) keeps the head on
  the cushion: HIC15 369, head peak 76 g, chest deflection 36 mm, no rim contact. In three
  sampled cases at cells 8, two put the head on the rim. The occupant has no stature
  input: the shipped dummy is one 50th-percentile male. Seat track does not separate the
  rim cases: the case furthest forward (+24.5 mm) stays on the cushion.

  | Sampled case | Seat track | Ignition | Inflator | Gas temperature | Vents | Cushion radius | Fabric `E t` | Pulse | Shoulder belt limit | Head on rim |
  |---|---|---|---|---|---|---|---|---|---|---|
  | seed 1 | -11.7 mm | 20.2 ms | 57 g over 21 ms | 690 K | 30 mm | 0.345 m | 2.9e4 N/m | 15.2 m/s, 35 g | 4.4 kN | at 83 ms, 750 N, head peak 150 g |
  | seed 2 | +24.5 mm | 15.9 ms | 49 g over 34 ms | 636 K | 31 mm | 0.337 m | 3.4e4 N/m | 15.0 m/s, 35 g | 4.6 kN | no; head peak 77 g |
  | seed 3 | -5.9 mm | 12.2 ms | 36 g over 29 ms | 468 K | 39 mm | 0.300 m | 2.3e4 N/m | 14.6 m/s, 39 g | 3.6 kN | at 76.5 ms, 3.0 kN (head peak 93 g at 56 ms, before the rim) |

  The rim cases differ from the others in two ways. The seed-1 case fires 5 ms later than the
  nominal case; its head reaches the rim late in the stroke, at 83 ms. The seed-3 case has the
  weakest bag of the set (least gas, coolest gas, largest vents, smallest cushion and
  softest fabric) with the hardest pulse and the lowest shoulder-belt limit. Three cases do
  not isolate a cause. Treat `head_rim_contact` as part of the result: in those settings
  the head striking the rim is what the model predicts.
- Coarse meshes (about 400 cushion vertices at `cells: 16`): wrinkles and fold details
  below 40 mm are not resolved.

## Train, verify, check drift

```bash
frontier run train --config src/frontier_nedo_airbag/configs/airbag.yaml       # GPU
frontier run train --config src/frontier_nedo_airbag/configs/airbag-cpu.yaml   # laptop
```

Every evaluation case runs with the fallback (`fallback: 0.05`: a step the learned solver
leaves above 5 % of its starting residual goes to L-BFGS) and reports the error quantiles
against the float64 reference, the fallback rate and the fraction of steps within
`tolerance` (2 mm).

Those numbers are per step. A deployment can still drift: small per-step errors add up
once the occupant loads the cushion. The study runs whole trajectories against the float64
reference and reports the position error over time and the screening values side by side:

```bash
python -m frontier_nedo_airbag.study --checkpoint last.pt --case nominal --out study/
```

Cases: `inflation`, `nominal`, `occupant`, `out-of-position`. Read the screening values
(pressure, volume, forces) rather than vertex positions: an unfolding cushion with almost
no bending stiffness can take several equally valid paths, so even two converged solvers
end tens of millimetres apart while their pressure and volume agree. Without a fallback,
treat forces and pressures after contact as indicative only. The fallback bounds the
residual of every step, not the trajectory; the study reports how close the screening
values come and how many classical iterations that costs. The measured numbers of the shipped
models are below.

## Shipped solver: four substeps per time step

`frontier_nedo_airbag.learned` ships a trained NeDO model (`models/airbag.pt`, weights and a
card, loaded without pickle) and runs it by default with every time step split into four
substeps (`substeps` scenario parameter: `dt` divided, `steps` multiplied, same end time).

```python
from frontier.solvers import build_problem
from frontier_nedo_airbag.learned import OCCUPANT, run, substepped

problem = build_problem("airbag/occupant", substepped(OCCUPANT | {"steps": 12}))
out = run(problem, 12, dtype="float64")  # one row per substep: ratio, iterations, fallback
```

or `python -m frontier_nedo_airbag.learned --macro-steps 12 --out run.json`.

On `airbag/occupant`, 12 time steps (48 substeps), no fallback taken:

| state | claim | substeps at the claim | iterations p50 / max | time per time step |
|---|---|---|---|---|
| float64 | 1e-3 | 47 of 48 (worst 0.021) | 30 / 60 | 2.0 s |
| float32 | 1e-2 | 48 of 48 | 18 / 28 | 1.3 s |

Float32 claims 1e-2 only: the round-off floor of the airbag's energy in float32 is about
6e-3 (1.2e-2 on the worst steps). Each substep stops at its claim or after 60 iterations,
and goes to L-BFGS when its ratio is still above 0.05. Started from the converged Newton
reference, one substep's position error is under 0.08 mm against the 2 mm tolerance.

Whole time steps do not meet the bar: the ratio stays at 0.02-0.045 and the error at
23-25 mm, whatever the model.

The first time step has more than one equilibrium. From the occupant start the learned step
settles about 12 mm from the Newton reference's first substep, at an energy not above it,
and the run follows that branch: 22-63 mm from the Newton trajectory over 12 time steps.

## Dummy model (`airbag/dummy`)

`models/airbag-dummy.pt` is a second NeDO model (113,380 parameters, weights and a card,
loaded without pickle), trained on `airbag/dummy` with the energy alone, in four substeps
per time step with float32 state. It needs the `occupant` extra:

```bash
pip install 'frontier-nedo-airbag[occupant]'
```

```python
from frontier_nedo_airbag.learned import DUMMY_MODEL, airbag_solver, card

solver = airbag_solver(DUMMY_MODEL)
card(DUMMY_MODEL)["held_out"]  # the numbers below
```

Nominal case of `configs/airbag-dummy.yaml`, 240 substeps (30 ms), on an RTX 2000 Ada:

| run | substeps finished | fallback | residual ratio p50 / p90 / max | error vs reference, max | penetration |
|---|---|---|---|---|---|
| learned only | 240 of 240 | none | 0.0098 / 0.031 / 0.067 | 0.39 mm | 0 mm |
| with fallback | 240 of 240 | 8 substeps (3.3 %) | 0.0098 / 0.033 / 0.065 | 1.53 mm | 0 mm |

- Bounds: error 2 mm, penetration 1 mm. The error is the largest vertex error of four
  substeps re-solved with the float64 reference along the run (`frontier-showcase`, high
  stage in four substeps).
- The larger error with the fallback (1.53 mm against 0.39 mm) is the check at substep 240,
  where neither run fell back. Each check re-solves one learned step from the run's own
  state. The two rollouts agree to 0.01 mm up to substep 128, and after the fallback at
  substep 191 they are 4-8 mm apart, so the assisted check starts from a state where the
  learned step errs more. The fallback's L-BFGS is in neither number; the checks at
  substeps 1, 81 and 160 are 0.01-0.04 mm in both runs.
- Where the fallback ran: substeps 5-9 and 12-13 (0.6-1.6 ms, as the gas starts to fill the
  cushion) and substep 191 (23.9 ms).
- In float32, 117 of 240 learned-only substeps end above the 1e-2 ratio that float32 claims
  for `models/airbag.pt`.
- Against the float64 Newton reference over 48 substeps per case, with the fallback (nominal
  and rear seat track): the per-substep RMS error is 0.0004-0.0005 mm at the median, 0.0034
  mm at most, with the fallback on 19-21 % of those substeps. L-BFGS alone gives
  0.027-0.029 mm. The learned-only run was not compared over those substeps.
- In whole time steps, which the model was not trained for, it misses both bounds: 2.41 mm
  and 1.42 mm, with the fallback on 72 % of steps.

**Whole rollout against the float64 reference.** The nominal case again, 240 substeps (30
ms), learned updates only. Each substep runs up to 60 iterations and passes the force test
of `configs/airbag-dummy.yaml` (`acceptance: force`, ratio 0.05, float64 state). The
comparison is with the float64 Newton reference's own 240-substep trajectory. The error is
the largest vertex distance at each substep. Measured on a CPU (Apple M-series) with
`scripts/evaluate_dummy.py`.

The dummy is accurate and the cushion is not yet. The occupant's bodies and injury signals
follow the reference closely. The cushion membrane drifts from about 22 ms on: its error
reaches 44 mm at most, 26 mm at the 90th percentile.



| acceptance ratio | substeps passed | fallback | iterations mean / max | error max / p90 / p50 | ms per substep |
|---|---|---|---|---|---|
| 0.05 | 240 of 240 | none | 15.0 / 17 | 44.0 / 26.4 / 1.96 mm | 578 |
| 0.02 (max 30 iterations) | 238 of 240 | none | 15.2 / 30 | 47.3 / 31.3 / 2.99 mm | 633 |
| 0.01 (max 120 iterations) | 235 of 240 | none | 19.5 / 120 | 52.2 / 34.4 / 3.12 mm | 1071 |
| 0.002 (max 120 iterations) | 188 of 240 | none | 42.2 / 120 | 35.4 / 20.6 / 3.05 mm | 1770 |

At the shipped ratio (0.05), the injury signals against the reference's are:

| signal | learned | reference | difference |
|---|---|---|---|
| HIC15 | 0.0922 | 0.0916 | +0.6 % |
| head peak | 4.20 g | 4.23 g | -0.7 % |
| pelvis peak | 30.7 g | 30.9 g | -0.7 % |
| chest deflection peak | 13.85 mm | 13.85 mm | -0.05 % |
| shoulder belt peak | 1903 N | 1903 N | -0.04 % |
| lap belt peak | 8626 N | 8626 N | 0.0 % |
| cushion peak pressure | 15.19 kPa | 15.12 kPa | +0.5 % |
| head excursion peak | 62.12 mm | 62.11 mm | +0.02 % |
| neck tension peak | 9.48 N | 9.99 N | -5.1 % |

- The error is in the cushion membrane. Every dummy body stays within 0.11 mm of the
  reference over the whole run (the sternum has the largest error, ratio 0.01 run). The
  error grows from 1.4 mm at substep 100 to 7.5 mm at substep 190, then to 26-44 mm over the
  last 50 substeps (24-30 ms), when the cushion is fully deployed.
- The reference does not amplify small differences. A start perturbed by up to 1e-7 m stays
  within 0.003 mm of it over 188 substeps. The drift is therefore the model's own error:
  per substep, the learned step is 0.0003-0.004 mm from the reference step at a ratio of 1e-4.
- Tighter acceptance does not reduce the drift: at ratio 0.01 it is larger, and at 0.002 the
  model fails a fifth of the substeps.
- The model trained with horizons up to 128 substeps, and the drift starts after that. The
  configs now train on horizons up to 256, which covers the whole 240-substep case:
  `configs/airbag-dummy-finetune.yaml` continues from this model, and
  `configs/airbag-dummy.yaml` trains a wider, two-layer network from scratch. Neither had
  finished a cloud run when this was written. Run them with
  `frontier projects run train-dummy-finetune --on cloud --gpu any --extra articulated`.
- The table above covers the nominal case only.

**Earlier failure, now fixed.** Before `frontier-nedo` capped the per-body log step length,
the learned-only run went NaN at substep 130 of 240 (16.1 ms), and the run with the fallback
did too. The module housing's step length (a body with no free vertex) rose every
iteration until float32's `exp` overflowed, and `exp(log_scale) * 0` gave NaN. The fallback
test (`ratio > 0.05`) let the NaN through. Both are fixed: the step length is capped, and a
non-finite step now falls back from the step's start with fresh solver memory.

This model covers `airbag/dummy`; `models/airbag.pt` covers the other scenarios. The two
were not run on the same case, so neither is claimed better than the other.

**Export.** The model exports in iteration mode (`frontier_deploy.learned_solver.export_solver`):
six ONNX graphs, run by ONNX Runtime without PyTorch. Over 4 parity steps, ONNX Runtime
matches PyTorch to 0.022 mm in position (2.2e-5 m), 0.3 % in the signals and 2.6e-7 in the gas
state. The iteration count is the same on every step, and the fallback runs on the same
step in both. One iteration takes 21.5 ms in ONNX Runtime against 67.6 ms in PyTorch, as
measured by the export's parity run on the cloud environment. For the export, the
dummy's signals compute as tensors, so they trace into the `finish` graph, and in float32,
because ONNX Runtime implements `atan` (the joint angles) for float32 only. Outside an
export they compute in float64 as before. The first attempt failed because the signals
were Python floats.

## Export

The shipped solver exports to an ONNX bundle that runs without PyTorch (`run.py`, numpy and
ONNX Runtime) and as an HTTP service, with frontier-deploy:

```python
from frontier_nedo_airbag.learned import export_bundle

manifest = export_bundle("airbag-bundle/", macro_steps=12)  # occupant case, 48 substeps
```

or `python -m frontier_nedo_airbag.learned --export --macro-steps 12 --out airbag-bundle/`.
Then `python airbag-bundle/run.py --steps 48`, or
`python -m frontier_deploy serve --model airbag-bundle/`.

The bundle uses frontier-deploy's iteration mode: one graph per part of a substep (first
iterate, contact anchor, gradient, one learned update, one fallback step, finish), looped by
the runtime with the default's rules: stop at a residual ratio of 1e-2 (float32) or after 60
updates, fall back above 0.05. The runtime finds the cushion's self-contact pairs within the
query radius and re-detects whenever anything has moved an eighth of it, as the PyTorch step
does, and passes only the pairs it found. The gas content is carried between substeps as
auxiliary state.

On `airbag/occupant`, 12 time steps (48 substeps), CPU, one thread:

| | value |
|---|---|
| bundle | 11.9 MB (graphs 11.3 MB) |
| substeps at the 1e-2 claim | 48 of 48 (median 0.0089, worst 0.00996) |
| updates per substep | mean 18.9, max 28 (the PyTorch step: 18 / 28) |
| fallbacks | none (residual, pair overflow) |
| pairs per detection | at most 4,011 |
| against the PyTorch loop | 3.2 mm over 8 substeps; the same loop started 1 µm away drifts 11 mm |

Per learned update the bundle takes about as long as the PyTorch step (1.1x on a shared
machine, timed interleaved); the float64 reference took about 10x longer per time step on
the same machine. An FMU of this bundle is not available yet: the FMU runs one graph per
step, and the loop needs a driver inside it. `run` reports the state of export under
`deployment`.

## Test

```bash
python -m pytest tests
```

Licence: Apache-2.0.
