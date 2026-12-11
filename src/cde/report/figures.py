"""README figures from a finished run (SPEC AC-10, F3). Reads Parquet only: never fits a model.

Style follows the dataviz method: fixed categorical slots (validated palette, light mode),
2 px lines, markers as a second encoding, recessive grid, legend for >= 2 series, direct
end labels for a few key lines, text in text inks, one y-axis per panel.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import polars as pl
from matplotlib import transforms
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ESTIMATOR_STYLE = {"ips": (SLOTS[0], "o"), "snips": (SLOTS[1], "s"), "dr": (SLOTS[2], "^")}
POLICY_STYLE: dict[str, tuple[str, str, str]] = {  # color, marker, linestyle
    "s": (SLOTS[0], "o", "-"),
    "t": (SLOTS[1], "s", "-"),
    "x": (SLOTS[2], "^", "-"),
    "dr": (SLOTS[3], "D", "-"),
    "likely_converters": (SLOTS[7], "v", "-"),
    "random": (TEXT_2, "", "--"),
    "oracle": (TEXT, "", ":"),
}
LABELS = {
    "s": "S-learner",
    "t": "T-learner",
    "x": "X-learner",
    "dr": "DR-learner",
    "likely_converters": "Likely converters",
    "random": "Random",
    "oracle": "Oracle (true τ)",
}
ESTIMATOR_LABELS = {"ips": "IPS", "snips": "SNIPS", "dr": "DR"}
DIRECT_LABELS = {"oracle", "likely_converters", "random"}


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)


def _label(name: str) -> str:
    return LABELS.get(name, name.upper())


_PENDING_LABELS: dict[int, tuple[Axes, list[tuple[float, float, str]]]] = {}


def _end_labels(ax: Axes, items: list[tuple[float, float, str]]) -> None:
    """Queue direct end labels; `_save` places them after every panel has its final y-limits."""
    _PENDING_LABELS[id(ax)] = (ax, items)


def _place_end_labels(ax: Axes, items: list[tuple[float, float, str]]) -> None:
    """Direct labels at line ends, spread vertically so they never overlap."""
    low, high = ax.get_ylim()
    gap = 0.07 * (high - low)
    figure = ax.figure
    assert isinstance(figure, Figure)
    placed: list[float] = []
    for x, y, text in sorted(items, key=lambda item: item[1]):
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        offset = transforms.offset_copy(ax.transData, fig=figure, x=8, units="points")
        ax.text(x, y_text, text, transform=offset, color=TEXT, va="center", fontsize=9)


MAX_COLS = 3  # wider figures shrink to unreadable text in a README


def _panels(n: int, title: str) -> tuple[Figure, list[Axes]]:
    cols = min(n, MAX_COLS)
    rows = -(-n // cols)
    fig, grid = plt.subplots(rows, cols, figsize=(5.2 * cols, 4 * rows), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, ha="left")
    axes = list(grid.flat)
    for unused in axes[n:]:
        fig.delaxes(unused)
    return fig, axes[:n]


def _save(fig: Figure, axes: list[Axes], path: Path) -> Path:
    seen: dict[str, Artist] = {}
    for ax in axes:  # union over panels: a series may exist in one panel only
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(label, handle)
    labels, handles = list(seen), list(seen.values())
    for ax in axes:
        spec = ax.get_subplotspec()
        if spec is not None and spec.colspan.start > 0:  # y label only on each row's first panel
            ax.set_ylabel("")
    for ax in axes:
        queued = _PENDING_LABELS.pop(id(ax), None)
        if queued:
            _place_end_labels(*queued)
    if len(handles) >= 2:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(len(handles), 7),
            frameon=False,
            labelcolor=TEXT,
            bbox_to_anchor=(0.5, -0.02),
        )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def error_vs_gamma(metrics: pl.DataFrame, path: Path) -> Path:
    """(a) Headline: mean |OPE error| per 1,000 customers vs confounding strength."""
    ok = metrics.filter((pl.col("status") == "ok") & (pl.col("policy_kind") == "learner"))
    modes = sorted(ok["mode"].unique())
    fig, axes = _panels(len(modes), r"Off-policy estimate error vs confounding strength $\gamma$")
    for ax, mode in zip(axes, modes, strict=True):
        data = (
            ok.filter(pl.col("mode") == mode)
            .group_by("estimator", "gamma")
            .agg((pl.col("error_abs") * 1000).mean().alias("err"))
            .sort("gamma")
        )
        ends: list[tuple[float, float, str]] = []
        for est, (color, marker) in ESTIMATOR_STYLE.items():
            d = data.filter(pl.col("estimator") == est)
            if d.height:
                ax.plot(
                    d["gamma"],
                    d["err"],
                    color=color,
                    marker=marker,
                    markersize=8,
                    linewidth=2,
                    label=ESTIMATOR_LABELS[est],
                )
                ends.append((d["gamma"][-1], d["err"][-1], ESTIMATOR_LABELS[est]))
        _end_labels(ax, ends)
        _style(
            ax,
            f"{mode} mode",
            r"confounding strength $\gamma$",
            "mean |error|, conversions per 1,000",
        )
    return _save(fig, axes, path)


def value_vs_budget(metrics: pl.DataFrame, path: Path) -> Path:
    """(b) True incremental conversions per 1,000 customers vs budget, at the strongest gamma."""
    ok = metrics.filter(pl.col("status") == "ok")
    gamma = float(ok["gamma"].to_numpy().max())
    ok = ok.filter(pl.col("gamma") == gamma)
    modes = sorted(ok["mode"].unique())
    fig, axes = _panels(
        len(modes), rf"True value of each targeting policy vs budget ($\gamma$ = {gamma})"
    )
    for ax, mode in zip(axes, modes, strict=True):
        data = (
            ok.filter(pl.col("mode") == mode)
            .unique(["seed", "policy", "budget"])
            .group_by("policy", "budget")
            .agg(((pl.col("truth") - pl.col("truth_nobody")) * 1000).mean().alias("value"))
            .sort("budget")
        )
        ends: list[tuple[float, float, str]] = []
        for policy, (color, marker, ls) in POLICY_STYLE.items():
            d = data.filter(pl.col("policy") == policy)
            if not d.height:
                continue
            ax.plot(
                d["budget"],
                d["value"],
                color=color,
                marker=marker or None,
                markersize=8,
                linestyle=ls,
                linewidth=2,
                label=_label(policy),
            )
            if policy in DIRECT_LABELS:
                ends.append((d["budget"][-1], d["value"][-1], _label(policy)))
        _end_labels(ax, ends)
        _style(
            ax,
            f"{mode} mode",
            "budget (share of customers offered)",
            "incremental conversions per 1,000",
        )
    return _save(fig, axes, path)


def qini_curves(qini: pl.DataFrame, path: Path) -> Path:
    """(c) Qini curves on the randomized hold-out at the strongest gamma, averaged over seeds."""
    gamma = float(qini["gamma"].to_numpy().max())
    q = qini.filter(pl.col("gamma") == gamma)
    modes = sorted(q["mode"].unique())
    fig, axes = _panels(len(modes), rf"Qini curves on the randomized hold-out ($\gamma$ = {gamma})")
    for ax, mode in zip(axes, modes, strict=True):
        data = (
            q.filter(pl.col("mode") == mode)
            .group_by("policy", "frac")
            .agg((pl.col("qini") * 1000).mean().alias("q"))
            .sort("frac")
        )
        end = data.filter(pl.col("frac") == 1.0)["q"].mean()
        assert isinstance(end, float)
        ax.plot([0, 1], [0, end], color=TEXT_2, linestyle="--", linewidth=2, label="Random")
        for policy, (color, _, ls) in POLICY_STYLE.items():
            d = data.filter(pl.col("policy") == policy)
            if d.height:
                ax.plot(
                    d["frac"], d["q"], color=color, linestyle=ls, linewidth=2, label=_label(policy)
                )
        _style(
            ax, f"{mode} mode", "share of customers targeted", "incremental conversions per 1,000"
        )
    return _save(fig, axes, path)


def propensity_histograms(propensity: pl.DataFrame, path: Path) -> Path:
    """(d) Overlap: logged propensity e(x) per gamma (first mode, seed; e does not depend on y)."""
    first = propensity.filter(
        (pl.col("mode") == propensity["mode"][0]) & (pl.col("seed") == propensity["seed"][0])
    )
    gammas = sorted(first["gamma"].unique())
    fig, axes = _panels(len(gammas), "Overlap: logging propensity e(x) in the biased logs")
    for ax, gamma in zip(axes, gammas, strict=True):
        d = first.filter(pl.col("gamma") == gamma).sort("bin_low")
        share = d["count"] / d["count"].sum()
        ax.bar(
            d["bin_low"],
            share,
            width=(d["bin_high"] - d["bin_low"]) * 0.9,
            align="edge",
            color=SLOTS[0],
            edgecolor=SURFACE,
            linewidth=2,
        )
        _style(ax, rf"$\gamma$ = {gamma}", "e(x)", "share of logged rows")
        ax.set_xlim(0, 1)
    return _save(fig, axes, path)


def build_report(run_dir: Path) -> list[Path]:
    metrics_path = run_dir / "metrics.parquet"
    if not metrics_path.exists():
        raise FileNotFoundError(f"{metrics_path} not found: is {run_dir} a finished run?")
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    metrics = pl.read_parquet(metrics_path)
    return [
        error_vs_gamma(metrics, out / "error_vs_gamma.png"),
        value_vs_budget(metrics, out / "value_vs_budget.png"),
        qini_curves(pl.read_parquet(run_dir / "qini.parquet"), out / "qini.png"),
        propensity_histograms(
            pl.read_parquet(run_dir / "propensity.parquet"), out / "propensity.png"
        ),
    ]
