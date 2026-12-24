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
- `airbag/occupant` does not last 40 ms: the 8 kPa tissue is too soft for the 35 g pulse and
  flows around the stiff cores into spikes. The converged float64 solution does the same
  (12 cells, `occupant_resolution` 7: stretched to 1.9 times its length at 16 ms, 3.3 times at
  40 ms), and the shipped model stays within 0.09 mm of it over the first 23 ms. A run stops
  with a reason where the tissue passes a stretch of 1.5. The numbers below for this problem
  cover its first 6 ms. Its interactive example is withdrawn.
- `airbag/dummy`: rigid links, joint stiffnesses chosen rather than fitted to a test
  device, a one-node chest, no seat-foam or belt webbing mesh. Its injury values are
  screening values for comparing designs, not certification numbers.
- `airbag/dummy`, learned model: the cushion leaves the 2 mm bound after about 20 ms and is up to
  30 mm from the float64 reference at the end of the nominal 30 ms case (30 updates per
  substep). The occupant and its injury signals stay close to the reference (see "Dummy
  model").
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
card(DUMMY_MODEL)["held_out"]  # solver settings, and the evaluation at 15 updates
```

The model was trained for 11,089 steps on horizons up to 128 substeps, then fine-tuned for
4,000 more steps on horizons of 128, 192 and 256 substeps, so that its training covers the
whole 240-substep case (`configs/airbag-dummy-finetune.yaml`, on one RTX PRO 4000 Blackwell
through Frontier's managed cloud, 3 h 45 min).

**The occupant is accurate over the whole deployment. The cushion is within 2 mm of the
reference for about the first 20 of 30 ms, not after.**

**How it is measured.** The nominal case, 240 substeps of 0.125 ms, on learned updates only
(no fallback). A substep passes the force test of `configs/airbag-dummy.yaml` (ratio 0.05,
float64 state). The error is the largest distance of a cushion vertex from the float64 Newton
reference's own trajectory at each substep. The reference is reproducible up to substep 189
(23.6 ms): started 1e-7 m away, it stays within 0.004 mm of itself. At substep 190 it takes
another branch and is 0.6 to 3.3 mm from itself until the end, so the errors are given for
substeps 1 to 189 and for the whole case.

**Learned updates per substep set the accuracy.** All substeps pass with no fallback at every
setting; the force test alone does not show the difference.

| updates per substep | GPU | substeps 1-189, max / p90 / p50 | within 2 mm | first above 2 mm | whole case, max / p90 / p50 | time per substep |
|---|---|---|---|---|---|---|
| 15 | RTX PRO 4000 Blackwell | 21.6 / 7.13 / 3.50 mm | 31 % | substep 59 | 52.0 / 37.3 / 4.46 mm | 2.3 s |
| **30 (default)** | RTX A4000 | 18.2 / 2.77 / 0.91 mm | 87 % | substep 165 | 29.7 / 18.3 / 1.11 mm | 7.2 s |
| 60 (accurate) | RTX A4000 | 15.3 / 1.58 / 0.47 mm | 92 % | substep 169 | 28.9 / 15.7 / 0.58 mm | 13.1 s |

"Within 2 mm" is the share of substeps 1 to 189. Set the updates with `iterations` in the
evaluation cases; `configs/airbag-dummy-evaluate.yaml` runs the shipped model on both cases.

**Speed.** The time per substep depends on the host as much as on the GPU: the same network
took 5.1 s at 30 updates and 8.1 to 10.5 s at 60 on an RTX 2000 Ada. The float64 reference takes
about 26 s per substep on that GPU, estimated from the length of a run that solved 180
substeps. By that estimate the learned solver is about 2 to 3 times faster than the
reference at 60 updates and 3.5 to 5 times at 30. Neither is real time.

**Occupant and cushion pressure over the whole case**, against the reference:

| signal | reference | 15 updates | 30 updates | 60 updates |
|---|---|---|---|---|
| HIC15 | 0.0916 | 0.0920 (+0.4 %) | 0.0914 (-0.2 %) | 0.0915 (-0.1 %) |
| head peak | 4.23 g | 4.25 g (+0.4 %) | 4.23 g (+0.0 %) | 4.24 g (+0.2 %) |
| pelvis peak | 30.93 g | 30.94 g (+0.0 %) | 30.88 g (-0.2 %) | 30.91 g (-0.1 %) |
| chest deflection peak | 13.85 mm | 13.94 mm (+0.6 %) | 13.92 mm (+0.5 %) | 13.92 mm (+0.5 %) |
| shoulder belt peak | 1903 N | 1899 N (-0.3 %) | 1899 N (-0.2 %) | 1899 N (-0.2 %) |
| lap belt peak | 8626 N | 8626 N (-0.0 %) | 8626 N (-0.0 %) | 8626 N (-0.0 %) |
| head excursion peak | 62.11 mm | 62.14 mm (+0.1 %) | 62.11 mm (+0.0 %) | 62.11 mm (+0.0 %) |
| neck tension peak | 9.99 N | 10.85 N (+8.6 %) | 10.04 N (+0.5 %) | 10.02 N (+0.3 %) |
| cushion peak pressure | 15.12 kPa | 16.27 kPa (+7.7 %) | 15.05 kPa (-0.4 %) | 15.09 kPa (-0.2 %) |

The bodies of the occupant stay within 0.08 mm of the reference at 30 and 60 updates and
0.11 mm at 15. The stored points of the neck are 0.81 mm from the reference's at the start
already, without a difference in pose. They lie on the link's principal axes of inertia, and
the neck is symmetric about its own axis, so two machines may choose the two other axes
differently: here turned by 1.9 degrees about the neck's axis. Its centre is within 0.01 µm
at the start and 1.4 µm after 240 substeps (60 updates), so the occupant's values are not affected. The torso's contact force is not accurate: it differs from the
reference by up to 40 % of its peak at 30 updates and 37 % at 60.

**Rear seat track.** The second evaluation case (seat 30 mm back, belt limit 3.5 kN) against
the reference of its first 180 substeps (22.5 ms):

| updates per substep | GPU | max / p90 / p50 | first above 2 mm |
|---|---|---|---|
| 15 | RTX 2000 Ada | 14.6 / 4.59 / 2.25 mm | substep 83 |
| 60 | RTX 2000 Ada | 4.79 / 0.79 / 0.48 mm | substep 169 |

Every substep passed with no fallback, at 15 and at 60 updates, also over all 240 substeps.
30 updates have not been measured on this case. In these 180 substeps the cushion does not load
the torso yet, so the comparison says little about the injury values of this case.

- **Where the drift comes from.** The cushion is left under-converged, and the force test does
  not see it: the occupant's links carry almost the whole residual (1,100 N at the median
  before ignition, of which the cushion's vertices hold 5 N). Restarted from the reference's
  own state, every one of 240 learned substeps at 15 updates ends at a higher potential than
  the reference's minimiser, so it is not another equilibrium. The cushion has almost no
  bending stiffness, so what one substep leaves stays in its velocity and adds to every later
  one.
- **After substep 190 the error is the model's, not only the branch.** It is about ten times
  the distance the reference moves from itself.
- **The rollout depends on the machine.** The same weights and settings (15 updates) on a
  laptop CPU (Apple M-series) give 18.6 / 8.63 / 3.12 mm for substeps 1 to 189, close to the
  GPU's 21.6 / 7.13 / 3.50 mm, but 33.1 mm instead of 52.0 mm at worst over the whole case.
  The two rollouts are 1.3 mm apart at ignition, up to 10.5 mm by substep 189 and up to
  50 mm after it. A difference of that size between two settings or two models is not a
  ranking.
- **A tighter ratio of the force test does not help**, because the test does not see the
  cushion. On the weights before the long-horizon fine-tune, at ratios of 0.02, 0.01 and
  0.002, the whole-case maximum stayed at 35 to 52 mm.
- **Fine-tuning on the inflation did not give better weights.** A fine-tune with episodes that
  ignite in their first 4 ms and up to 60 updates lowered the largest error in substeps 1 to
  189 (7.8 mm at 60 updates) and the median (0.26 mm), but raised the 90th percentile (2.25
  mm), and at 15 updates it doubled the median error on the rear seat track (4.4 mm). It is
  not shipped.

**Previous model: earlier failure, now fixed.** Before `frontier-nedo` capped the per-body
log step length, the previous model's learned-only run went NaN at substep 130 of 240 (16.1
ms), and the run with the fallback did too. The module housing's step length (a body with
no free vertex) rose every iteration until float32's `exp` overflowed, and
`exp(log_scale) * 0` gave NaN. The fallback test (`ratio > 0.05`) let the NaN through. Both
are fixed: the step length is capped, and a non-finite step now falls back from the step's
start with fresh solver memory. The card keeps the previous model's earlier checks under
`held_out.previous_model`.

This model covers `airbag/dummy`; `models/airbag.pt` covers the other scenarios. The two
were not run on the same case, so neither is claimed better than the other.

**Export.** The model exports in iteration mode (`frontier_deploy.learned_solver.export_solver`):
six ONNX graphs, run by ONNX Runtime without PyTorch. Over 4 closed-loop steps of the nominal
case ONNX Runtime matched PyTorch to 0.022 mm in position (2.2e-5 m), 0.74 % in the signals
and 1.4e-6 in the gas and belt state, with no fallback. The number of updates was the same on
3 of 4 steps; PyTorch itself, started 1 µm away, keeps it on 2 of 4 and moves 0.056 mm. One
update took 14.8 ms in ONNX Runtime against 50.2 ms in PyTorch on an RTX 2000 Ada cloud
environment. For the export, the dummy's signals compute as tensors, so
they trace into the `finish` graph, and in float32, because ONNX Runtime implements `atan`
(the joint angles) for float32 only. Outside an export they compute in float64 as before.
Export it with `python -m frontier_nedo_airbag.learned --export --model airbag-dummy --out
bundle/`. The bundle stops a substep at a residual ratio of 1e-2 or after 60 updates, so it can
stop before the 30 or 60 updates of the table above, whose accuracy it does not claim.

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
