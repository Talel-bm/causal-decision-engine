"""Experiment config: YAML → validated, typed, immutable dataclasses (SPEC AC-11).

Validation is hand-written (D-005): every error names the dotted key, and an unknown
key suggests the closest valid one.
"""

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

LEARNERS = ("s", "t", "x", "dr")
ESTIMATORS = ("ips", "snips", "dr")
MODES = ("real", "semisynthetic")
DATASETS = ("hillstrom", "criteo", "synthetic")


class ConfigError(ValueError):
    """The experiment config is invalid; the message names the key."""


@dataclass(frozen=True)
class DatasetConfig:
    name: Literal["hillstrom", "criteo", "synthetic"]
    treatment: Literal["womens", "mens"] = "womens"  # hillstrom only
    outcome: Literal["conversion", "visit"] = "conversion"
    n_rows: int = 4000  # synthetic only
    path: Path | None = None  # override for the default data location


@dataclass(frozen=True)
class SplitConfig:
    holdout_frac: float | None = None
    pool_size: int | None = None
    holdout_size: int | None = None  # stratified random cap on the hold-out (truth set)


@dataclass(frozen=True)
class SimulatorConfig:
    gammas: tuple[float, ...]
    engagement: dict[str, float] | Literal["auto"]
    eps: float = 0.05
    log1p: tuple[str, ...] = ()  # features log1p-transformed before standardizing
    min_rows: int = 1000


@dataclass(frozen=True)
class SemisyntheticConfig:
    target_ate: float
    tau_feature: str
    base_rate: float | None = None  # None: keep the fitted control-arm base rate


@dataclass(frozen=True)
class OpeConfig:
    clip: float = 0.01
    bootstrap: int = 200


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset: DatasetConfig
    split: SplitConfig
    modes: tuple[str, ...]
    simulator: SimulatorConfig
    learners: tuple[str, ...]
    budgets: tuple[float, ...]
    estimators: tuple[str, ...]
    semisynthetic: SemisyntheticConfig | None = None
    ope: OpeConfig = field(default_factory=OpeConfig)
    seeds: tuple[int, ...] = (0,)
    crossfit_folds: int = 5


class _Section:
    """Reads one mapping, tracking which keys were used so leftovers can be reported."""

    def __init__(self, raw: object, prefix: str, allowed: tuple[str, ...]) -> None:
        if not isinstance(raw, dict):
            raise ConfigError(f"'{prefix or 'config'}' must be a mapping")
        self.raw: dict[str, Any] = raw
        self.prefix = prefix
        for key in raw:
            if key not in allowed:
                close = difflib.get_close_matches(str(key), allowed, n=1)
                hint = f"; did you mean '{close[0]}'?" if close else ""
                raise ConfigError(f"unknown key '{self.key(str(key))}'{hint}")

    def key(self, name: str) -> str:
        return f"{self.prefix}.{name}" if self.prefix else name

    def get(self, name: str, kind: type | tuple[type, ...], default: Any = ...) -> Any:
        if name not in self.raw:
            if default is ...:
                raise ConfigError(f"missing key '{self.key(name)}'")
            return default
        value = self.raw[name]
        if value is None and default is None:  # explicit `null` for an optional key
            return None
        if isinstance(value, bool) or not isinstance(value, kind):
            names = kind.__name__ if isinstance(kind, type) else "/".join(k.__name__ for k in kind)
            raise ConfigError(f"'{self.key(name)}' must be {names}, got {value!r}")
        return value

    def number(self, name: str, default: Any = ...) -> Any:
        value = self.get(name, (int, float), default)
        return float(value) if value is not None and value is not ... else value

    def numbers(self, name: str) -> tuple[float, ...]:
        values = self.get(name, list)
        if not values or not all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in values
        ):
            raise ConfigError(f"'{self.key(name)}' must be a non-empty list of numbers")
        return tuple(float(v) for v in values)

    def choices(self, name: str, allowed: tuple[str, ...], what: str) -> tuple[str, ...]:
        values = self.get(name, list)
        if not values:
            raise ConfigError(f"'{self.key(name)}' must not be empty")
        for v in values:
            if v not in allowed:
                raise ConfigError(
                    f"unknown {what} '{v}' in '{self.key(name)}' (allowed: {allowed})"
                )
        return tuple(values)


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ConfigError(message)


def _dataset(raw: object) -> DatasetConfig:
    s = _Section(raw, "dataset", ("name", "treatment", "outcome", "n_rows", "path"))
    name = s.get("name", str)
    _check(name in DATASETS, f"'dataset.name' must be one of {DATASETS}, got {name!r}")
    treatment = s.get("treatment", str, "womens")
    _check(
        treatment in ("womens", "mens"),
        f"'dataset.treatment' must be womens/mens, got {treatment!r}",
    )
    outcome = s.get("outcome", str, "conversion")
    _check(
        outcome in ("conversion", "visit"),
        f"'dataset.outcome' must be conversion/visit, got {outcome!r}",
    )
    n_rows = s.get("n_rows", int, 4000)
    _check(n_rows >= 100, "'dataset.n_rows' must be >= 100")
    path = s.get("path", str, None)
    return DatasetConfig(name, treatment, outcome, n_rows, Path(path) if path else None)


def _split(raw: object) -> SplitConfig:
    s = _Section(raw, "split", ("holdout_frac", "pool_size", "holdout_size"))
    frac = s.number("holdout_frac", None)
    pool = s.get("pool_size", int, None)
    _check(
        (frac is None) != (pool is None), "split needs exactly one of 'holdout_frac' or 'pool_size'"
    )
    _check(frac is None or 0.0 < frac < 1.0, f"'split.holdout_frac' must be in (0, 1), got {frac}")
    _check(pool is None or pool > 0, f"'split.pool_size' must be > 0, got {pool}")
    cap = s.get("holdout_size", int, None)
    _check(cap is None or cap > 0, f"'split.holdout_size' must be > 0, got {cap}")
    return SplitConfig(frac, pool, cap)


def _simulator(raw: object) -> SimulatorConfig:
    s = _Section(raw, "simulator", ("gammas", "engagement", "eps", "log1p", "min_rows"))
    gammas = s.numbers("gammas")
    _check(all(g >= 0 for g in gammas), "'simulator.gammas' must all be >= 0")
    eps = s.number("eps", 0.05)
    _check(0.0 < eps < 0.5, f"'simulator.eps' must be in (0, 0.5), got {eps}")
    engagement = s.get("engagement", (dict, str))
    if isinstance(engagement, str):
        _check(
            engagement == "auto", "'simulator.engagement' must be 'auto' or a feature→weight map"
        )
    else:
        _check(
            bool(engagement) and all(isinstance(w, int | float) for w in engagement.values()),
            "'simulator.engagement' must map feature names to numeric weights",
        )
        engagement = {str(k): float(v) for k, v in engagement.items()}
    log1p = tuple(str(v) for v in s.get("log1p", list, []))
    min_rows = s.get("min_rows", int, 1000)
    return SimulatorConfig(gammas, engagement, eps, log1p, min_rows)


def _semisynthetic(raw: object) -> SemisyntheticConfig:
    s = _Section(raw, "semisynthetic", ("target_ate", "tau_feature", "base_rate"))
    ate = s.number("target_ate")
    _check(-1.0 < ate < 1.0, f"'semisynthetic.target_ate' must be in (-1, 1), got {ate}")
    base = s.number("base_rate", None)
    _check(base is None or 0.0 < base < 1.0, "'semisynthetic.base_rate' must be in (0, 1)")
    return SemisyntheticConfig(ate, s.get("tau_feature", str), base)


def _ope(raw: object) -> OpeConfig:
    s = _Section(raw, "ope", ("clip", "bootstrap"))
    clip = s.number("clip", 0.01)
    _check(0.0 <= clip < 0.5, f"'ope.clip' must be in [0, 0.5), got {clip}")
    bootstrap = s.get("bootstrap", int, 200)
    _check(bootstrap >= 10, "'ope.bootstrap' must be >= 10")
    return OpeConfig(clip, bootstrap)


TOP_LEVEL = (
    "name", "seeds", "dataset", "split", "modes", "simulator", "semisynthetic",
    "learners", "budgets", "estimators", "ope", "crossfit_folds",
)  # fmt: skip


def parse_config(raw: object) -> ExperimentConfig:
    s = _Section(raw, "", TOP_LEVEL)
    modes = s.choices("modes", MODES, "mode")
    budgets = s.numbers("budgets")
    _check(all(0.0 <= b <= 1.0 for b in budgets), "'budgets' must all be in [0, 1]")
    seeds = s.get("seeds", list, [0])
    _check(
        bool(seeds) and all(isinstance(v, int) and not isinstance(v, bool) for v in seeds),
        "'seeds' must be a non-empty list of ints",
    )
    folds = s.get("crossfit_folds", int, 5)
    _check(folds >= 2, f"'crossfit_folds' must be >= 2, got {folds}")
    semisynthetic = _semisynthetic(s.raw["semisynthetic"]) if "semisynthetic" in s.raw else None
    _check(
        "semisynthetic" not in modes or semisynthetic is not None,
        "mode 'semisynthetic' needs a 'semisynthetic' section",
    )
    return ExperimentConfig(
        name=s.get("name", str),
        dataset=_dataset(s.get("dataset", dict)),
        split=_split(s.get("split", dict)),
        modes=modes,
        simulator=_simulator(s.get("simulator", dict)),
        learners=s.choices("learners", LEARNERS, "learner"),
        budgets=budgets,
        estimators=s.choices("estimators", ESTIMATORS, "estimator"),
        semisynthetic=semisynthetic,
        ope=_ope(s.raw.get("ope", {})),
        seeds=tuple(seeds),
        crossfit_folds=folds,
    )


def load_config(path: Path) -> ExperimentConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    return parse_config(raw)
