# NeDO experiments

Trained models that simulate cables, soft organs, guidewires, seals and fabrics, each one ready
to run on your own GPU with one command. They are built on
[NeDO](https://github.com/DimensionLab/frontier-nedo), a small network that learned to balance
forces from the physics alone, without simulation data.

![A wiring harness bends as a car door opens and closes](media/harness-door.webp)

*A car door harness over a full opening and closing, solved by the trained harness model without a
classical solver. Largest distance to a converged reference: 0.35 mm. Solved beforehand; the door
panels are decoration.*

## Install

You need Linux with an NVIDIA GPU (1 GB of free GPU memory is enough for these examples), 20 GB of
free disk and [uv](https://docs.astral.sh/uv/getting-started/installation/). No Frontier account
or server is needed.

```bash
git clone https://github.com/DimensionLab/frontier-nedo-experiments && cd frontier-nedo-experiments
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

No machine at hand? See
[Run it on any GPU](https://github.com/DimensionLab/frontier-sdk/blob/main/docs/run-on-any-gpu.md).

## First result

```bash
python -m frontier.examples run organ-probe --picture organ.png --film organ.gif
```

A surgical probe presses a soft organ and sweeps along it. The command says what it is doing, and
after about a minute and a half it prints

```text
Liver lobe under a laparoscopic probe
All 72 time steps solved by the trained model, no classical solver.
Time to solve: 15 s on cuda:0
force: 0.7003 N at the end, largest 2.037 N
...
Picture: organ.png
Film: organ.gif
```

Open `organ.gif`. Your forces should agree to about two digits.

## All examples

| Example | What is solved | Solver | GPU memory | RTX 2000 Ada | RTX A4000 |
|---|---|---|---|---|---|
| `organ-probe` | A soft organ under a laparoscopic probe | trained | 0.3 GB | 92 s | 93 s |
| `guidewire` | A guidewire pushed and rolled through two vessel bends | trained | 0.3 GB | 78 s | 113 s |
| `door-harness` | A cable harness through a moving car door hinge | trained | 0.3 GB | 256 s | 499 s |
| `oring-seal` | An O-ring squeezed in its groove | trained | 0.2 GB | 111 s | 72 s |
| `composite-forming` | A woven blank formed over a double dome | trained; a classical solver finishes 2 to 7 of 60 steps | 0.3 GB | 39 s | 84 s |

The last two columns are single measured runs from the command to the finished picture and film, both on
rented machines with 16 GB of GPU memory. The A4000 machine has a processor from 2017, and the processor
matters as much as the card. The RTX 2000 Ada was measured with an earlier version that drew more slowly.
Installing took 2 to 6 minutes before that, mostly for the download. The command prints how many steps
a classical solver had to finish. `python -m frontier.examples describe door-harness`
lists the inputs you can change with `--params`, and `--level coarse` or `fine` changes the mesh.

| | |
|---|---|
| ![A guidewire moves through a bent vessel](media/guidewire.webp) | ![An airbag unfolds towards a seated dummy](media/airbag-dummy.webp) |
| *Guidewire, trained model alone. Largest distance to the reference: 0.14 mm. Shown at the motion's own speed.* | *Airbag and belted dummy, trained model alone. The cushion stays within 2 mm of the reference for the first 21 ms and is up to 29 mm away at the end, where the reference itself is no longer reproducible. Solved beforehand, shown at 1/333 speed.* |

## The four projects

| Folder | What it simulates |
|---|---|
| [`surgical/`](surgical) | Soft tissue under instruments, guidewires, sutures |
| [`harness/`](harness) | Cables, hoses and wiring harnesses with clips and moving parts |
| [`industrial/`](industrial) | Seals, composites, membranes, structures; fluid and structure together |
| [`airbag/`](airbag) | Driver airbag and occupant |

Each folder holds the problems, scenes, trained models and training settings of its field as a
Python package under `extensions/`, with its own README. `airbag/dummy` also needs
`uv pip install -e './airbag/extensions/frontier-nedo-airbag[occupant]'`.

## In the Frontier app

Each folder is also a project for [Frontier](https://frontier.dimensionlab.org), a commercial
platform: `frontier.project.toml` names its runs, and

```bash
frontier projects sync harness
frontier projects run train --dir harness --smoke
```

opens it there, with live curves, 3D results in the browser, training on your own machines or
rented ones, and deployment. This part needs the `frontier` program and a Frontier server; the
examples above do not.

## Change it

Edit the code under `<project>/extensions/`; the install above already uses it. To change the
network itself, follow
[Change the network](https://github.com/DimensionLab/frontier-nedo/blob/main/docs/change-the-network.md)
in the NeDO repository.

## Licence, citation, help

Apache-2.0, see [LICENSE](LICENSE). In research, cite Zhou, Zhou, Cao, Macklin and Chen, *Neural
Deformable Optimizer*, 2026 (<https://zhoujingyu.com/nedo/>), and link this repository.
[Open an issue](https://github.com/DimensionLab/frontier-nedo-experiments/issues) with the
command, its output and the output of `nvidia-smi`.
