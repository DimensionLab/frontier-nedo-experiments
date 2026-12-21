# NeDO experiments

Four Frontier projects built on the [Neural Deformation Optimizer](https://github.com/DimensionLab/frontier-nedo)
(NeDO), a learned solver that is trained on a problem's energy alone, with no dataset. Each
folder is a project as code: open it on a Frontier on your own computer, on your company's
Frontier server or on Frontier cloud, train its models, check them against a reference solver
and change the code when the stock solver does not fit.

| Folder | Project in Frontier | What it simulates |
|---|---|---|
| [`airbag/`](airbag) | NeDO airbag example | Driver airbag inflation and deployment against an occupant |
| [`surgical/`](surgical) | NeDO surgical example | Real-time soft tissue, organ probing, guidewire insertion |
| [`harness/`](harness) | NeDO harness example | Cable, hose and wiring-harness routing with clips and walls |
| [`industrial/`](industrial) | NeDO industrial example | Seals, composites, membranes, structures; hybrid fluid-structure interaction for sails, solar trackers and soft grippers |

Each project holds `frontier.project.toml` (the project, the extensions it uses, its runs)
and its own code under `extensions/`: the problems, scenes, references and studies of that
domain, as a Frontier extension on top of NeDO.

## Open a project

You need the `frontier` command and a Frontier to talk to: the desktop app's local server,
your own server, or Frontier cloud (`frontier login`).

```sh
git clone https://github.com/DimensionLab/frontier-nedo-experiments
cd frontier-nedo-experiments
frontier projects sync harness             # creates "NeDO harness example", installs NeDO and the project's code
frontier projects run train --dir harness --smoke              # a two-minute check
frontier projects run train --dir harness --on cloud           # the full training on a cloud GPU
```

or, without cloning first:

```sh
frontier projects clone "https://github.com/DimensionLab/frontier-nedo-experiments#subdirectory=harness"
```

Runs, models, verification reports and deployments then appear in the project in the app.

## Change the code

Everything domain-specific is in `<project>/extensions/`. Edit it in any editor and keep the
server up to date while you work:

```sh
frontier plugins dev harness/extensions/frontier-nedo-harness --remote
```

When the stock NeDO network does not fit a problem (a run misses its verification bound, the
residual stalls), fork it next to the project's code: copy
[frontier-nedo](https://github.com/DimensionLab/frontier-nedo) into `extensions/`, give it a new
name, change the architecture, and list it in `frontier.project.toml` with `path =`.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
