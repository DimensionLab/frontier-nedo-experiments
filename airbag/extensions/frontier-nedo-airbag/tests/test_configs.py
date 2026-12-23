# SPDX-License-Identifier: Apache-2.0
"""The shipped training configurations parse, and the gas counts as a load."""

from __future__ import annotations

from importlib.resources import files

import pytest
import yaml

from frontier_nedo_airbag import InflatorVentGas

CONFIGS = sorted(p.name for p in (files("frontier_nedo_airbag") / "configs").iterdir())


def test_gas_is_a_load_term() -> None:
    # force-balance acceptance measures a step against its loads (Problem.load_scale)
    assert InflatorVentGas.load is True


@pytest.mark.parametrize("name", [n for n in CONFIGS if n.endswith(".yaml")])
def test_config_parses(name: str) -> None:
    config = pytest.importorskip("frontier_train.learned_solver.config")
    raw = yaml.safe_load((files("frontier_nedo_airbag") / "configs" / name).read_text())
    cfg = config.LearnedSolverConfig.model_validate(raw)
    assert cfg.eval.cases


@pytest.mark.parametrize("name", ["airbag-dummy.yaml", "airbag-dummy-finetune.yaml"])
def test_dummy_configs_cover_the_whole_deployment(name: str) -> None:
    raw = yaml.safe_load((files("frontier_nedo_airbag") / "configs" / name).read_text())
    longest = max(c["steps"] for c in raw["eval"]["cases"])
    assert max(raw["train"]["horizons"]) >= longest  # training episodes reach the rollout
    for case in raw["eval"]["cases"]:
        assert case["acceptance"] == "force" and case["precise"] is True
