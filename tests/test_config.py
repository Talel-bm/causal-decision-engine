from pathlib import Path
from typing import Any

import pytest
import yaml

from cde.config import ConfigError, load_config, parse_config

SMOKE = Path(__file__).parents[1] / "configs" / "smoke.yaml"


def smoke() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    return data


def test_smoke_config_loads_with_values() -> None:
    cfg = load_config(SMOKE)
    assert cfg.name == "smoke"
    assert cfg.dataset.name == "synthetic"
    assert cfg.split.holdout_frac == 0.3
    assert cfg.split.pool_size is None
    assert cfg.simulator.gammas == (0.0, 2.0)
    assert cfg.simulator.engagement == {"X_0": 1.0, "X_1": -1.0}
    assert cfg.learners == ("s", "t", "x", "dr")
    assert cfg.budgets == (0.1, 0.3, 0.5)
    assert cfg.ope.bootstrap == 50


def test_defaults_fill_optional_sections() -> None:
    raw = smoke()
    for key in ("ope", "crossfit_folds", "seeds"):
        raw.pop(key)
    cfg = parse_config(raw)
    assert cfg.seeds == (0,)
    assert cfg.crossfit_folds == 5
    assert cfg.ope.clip == 0.01
    assert cfg.ope.bootstrap == 200


def test_unknown_key_is_named_with_suggestion() -> None:
    raw = smoke()
    raw["simulator"]["gama"] = raw["simulator"].pop("gammas")
    with pytest.raises(ConfigError, match=r"unknown key 'simulator\.gama'.*did you mean 'gammas'"):
        parse_config(raw)


def test_unknown_top_level_key() -> None:
    raw = smoke() | {"budget": [0.1]}
    with pytest.raises(ConfigError, match=r"unknown key 'budget'.*did you mean 'budgets'"):
        parse_config(raw)


def test_missing_required_key() -> None:
    raw = smoke()
    raw.pop("learners")
    with pytest.raises(ConfigError, match="missing key 'learners'"):
        parse_config(raw)


@pytest.mark.parametrize("frac", [0.0, 1.0, 1.2])
def test_holdout_frac_bounds(frac: float) -> None:
    raw = smoke()
    raw["split"]["holdout_frac"] = frac
    with pytest.raises(ConfigError, match=r"split\.holdout_frac"):
        parse_config(raw)


def test_split_needs_exactly_one_of_frac_or_pool() -> None:
    raw = smoke()
    raw["split"]["pool_size"] = 100
    with pytest.raises(ConfigError, match="exactly one of"):
        parse_config(raw)
    raw["split"] = {}
    with pytest.raises(ConfigError, match="exactly one of"):
        parse_config(raw)


def test_holdout_size_is_optional_and_positive() -> None:
    raw = smoke()
    assert parse_config(raw).split.holdout_size is None
    raw["split"]["holdout_size"] = 500
    assert parse_config(raw).split.holdout_size == 500
    raw["split"]["holdout_size"] = 0
    with pytest.raises(ConfigError, match=r"split\.holdout_size"):
        parse_config(raw)


@pytest.mark.parametrize("budget", [-0.1, 1.5])
def test_budget_bounds(budget: float) -> None:
    raw = smoke()
    raw["budgets"] = [0.1, budget]
    with pytest.raises(ConfigError, match=r"budgets.*\[0, 1\]"):
        parse_config(raw)


def test_budget_edges_are_allowed() -> None:
    raw = smoke()
    raw["budgets"] = [0.0, 1.0]
    assert parse_config(raw).budgets == (0.0, 1.0)


def test_negative_gamma_rejected() -> None:
    raw = smoke()
    raw["simulator"]["gammas"] = [-1.0]
    with pytest.raises(ConfigError, match=r"simulator\.gammas"):
        parse_config(raw)


@pytest.mark.parametrize(("key", "value"), [("eps", 0.0), ("eps", 0.5)])
def test_eps_bounds(key: str, value: float) -> None:
    raw = smoke()
    raw["simulator"][key] = value
    with pytest.raises(ConfigError, match=r"simulator\.eps"):
        parse_config(raw)


def test_unknown_learner_and_estimator() -> None:
    raw = smoke()
    raw["learners"] = ["s", "r"]
    with pytest.raises(ConfigError, match="unknown learner 'r'"):
        parse_config(raw)
    raw = smoke()
    raw["estimators"] = ["ips", "dm"]
    with pytest.raises(ConfigError, match="unknown estimator 'dm'"):
        parse_config(raw)


def test_dataset_specific_options() -> None:
    raw = smoke()
    raw["dataset"] = {"name": "hillstrom", "treatment": "kids"}
    with pytest.raises(ConfigError, match=r"dataset\.treatment"):
        parse_config(raw)
    raw["dataset"] = {"name": "criteo", "outcome": "visit"}
    raw["split"] = {"pool_size": 1000}
    cfg = parse_config(raw)
    assert cfg.dataset.outcome == "visit"
    assert cfg.split.pool_size == 1000


def test_engagement_auto_is_allowed() -> None:
    raw = smoke()
    raw["simulator"]["engagement"] = "auto"
    assert parse_config(raw).simulator.engagement == "auto"


def test_wrong_type_is_named() -> None:
    raw = smoke()
    raw["crossfit_folds"] = "five"
    with pytest.raises(ConfigError, match=r"crossfit_folds.*int"):
        parse_config(raw)
    raw["crossfit_folds"] = 1
    with pytest.raises(ConfigError, match=r"crossfit_folds.*>= 2"):
        parse_config(raw)


def test_invalid_yaml_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)


def test_explicit_null_for_optional_key_means_default() -> None:
    raw = smoke()
    raw["semisynthetic"]["base_rate"] = None
    assert parse_config(raw).semisynthetic is not None
    assert parse_config(raw).semisynthetic.base_rate is None  # type: ignore[union-attr]


def test_explicit_null_for_required_key_is_rejected() -> None:
    raw = smoke()
    raw["semisynthetic"]["target_ate"] = None
    with pytest.raises(ConfigError, match=r"semisynthetic.target_ate"):
        parse_config(raw)
