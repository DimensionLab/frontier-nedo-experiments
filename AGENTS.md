# NeDO experiments: notes for AI coding agents

This repository holds four Frontier projects as code (`airbag/`, `surgical/`, `harness/`,
`industrial/`). In each, `frontier.project.toml` names the project, the extensions it needs and
its runs; `extensions/frontier-nedo-<area>/` is the project's own extension code (a Python
package on top of frontier-nedo: problems defined by their energy, scenes, references).

- Open a project on the configured Frontier server: `frontier projects sync <folder>`.
- Start a run: `frontier projects run <run> --dir <folder>` (`--smoke` for a quick check,
  `--on cloud` for a cloud GPU).
- While editing an extension: `frontier plugins dev <folder>/extensions/<package> --remote`.
- Tests of an extension: `uv venv && uv pip install -e <package> pytest && .venv/bin/python -m pytest <package>/tests`
  (the Frontier SDK and frontier-nedo must be installable: see each package's README).
- The Frontier guide for agents is at `https://<server>/llms.txt`.

Keep every path relative to the project folder; never add machine-specific paths or data.
