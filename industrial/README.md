# Seals, composites, membranes and structures

One of the four projects of [NeDO experiments](../README.md). Install once from that folder, then:

```bash
python -m frontier.examples run oring-seal --picture oring-seal.png --film oring-seal.gif
python -m frontier.examples run composite-forming --picture composite-forming.png --film composite-forming.gif
```

In `composite-forming` a classical solver finishes 7 of the 60 steps.

- [What it can simulate, the models and their accuracy](extensions/frontier-nedo-industrial/README.md)
- `extensions/frontier-nedo-industrial/src/`: the code, the trained models and the training settings
- `frontier.project.toml`: the same as a project for the Frontier app
