from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter, PercentFormatter

from var_engine.tail_risk import distribution_name, unit_risk

COLORS = {
    "Variance-Covariance": "#1f77b4",
    "Variance-Covariance (EWMA)": "#ff7f0e",
    "Historical Simulation": "#2ca02c",
    "Monte Carlo (normal)": "#17becf",
    "Monte Carlo (Student-t)": "#9467bd",
    "Parametric (Student-t)": "#d95f02",
}
PAPER_COLORS = {"Empirical": "black", "Normal": "#1b9e77", "Student-t": "#d95f02"}
DOF_COLORS = ["#7f2704", "#e6550d", "#fdae6b"]
ZONE_COLORS = {"Green": "#2ca02c", "Yellow": "#f2c037", "Red": "#d62728"}


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.family": "serif",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
        }
    )


def plot_fixed_and_rolling(losses: pd.Series, fixed: pd.Series, rolling: pd.DataFrame, level: float):
    window = losses.loc[rolling.index]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(window, color="darkgrey", lw=0.6, label="Loss")
    for model, threshold in fixed.items():
        ax.axhline(threshold, color=PAPER_COLORS[model], ls="--", lw=1.2, label=f"{model} (fixed)")
    for model in rolling:
        ax.plot(rolling[model], color=COLORS[model], lw=1.4, label=f"{model} (rolling)")
    ax.set_ylim(0, 1.05 * window.max())
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel(f"Daily loss and {level:.0%} VaR")
    ax.legend(ncols=2, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_backtest(losses: pd.Series, var: pd.DataFrame, level: float):
    window = losses.loc[var.index]
    fig, axes = plt.subplots(var.shape[1], 1, figsize=(11, 2.4 * var.shape[1]), sharex=True, sharey=True)
    for ax, model in zip(np.atleast_1d(axes), var):
        hits = window > var[model]
        ax.plot(window, color="darkgrey", lw=0.6, label="Loss")
        ax.plot(var[model], color=COLORS[model], lw=1.3, label=f"{level:.0%} VaR")
        ax.plot(window[hits], "o", color="#d62728", ms=3, label=f"Violations ({hits.sum()})")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, 1.05 * max(window.max(), var.max().max()))
        ax.set_title(model)
        ax.legend(loc="upper right", ncols=3, fontsize=8)
    fig.tight_layout()
    return fig


def plot_traffic_light(hits: pd.DataFrame, n_days: int = 250):
    counts = hits.astype(int).rolling(n_days).sum().dropna()
    top = counts.max().max() + 2
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for zone, low, high in [("Green", 0, 4.5), ("Yellow", 4.5, 9.5), ("Red", 9.5, top)]:
        ax.axhspan(low, high, color=ZONE_COLORS[zone], alpha=0.15, lw=0)
    for model in counts:
        ax.plot(counts[model], color=COLORS[model], lw=1.5, label=model)
    ax.set_ylim(0, top)
    ax.set_ylabel(f"Violations in the last {n_days} days")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_dof(dof: pd.Series):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.step(dof.index, dof, where="post", color=COLORS["Monte Carlo (Student-t)"], lw=1.5)
    ax.set_ylabel("Degrees of freedom")
    ax.set_ylim(0, 1.1 * dof.max())
    fig.tight_layout()
    return fig


def plot_simulation_error(errors: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    for level, color in zip(errors, ["#1f77b4", "#d62728"]):
        ax.loglog(errors.index, errors[level], "o-", color=color, label=f"{level:.0%} VaR")
    reference = errors.iloc[0].mean() * np.sqrt(errors.index[0] / errors.index)
    ax.loglog(errors.index, reference, color="black", ls="--", lw=1, label="Slope of -1/2")
    ax.set_yticks([0.003, 0.01, 0.03, 0.06])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Number of draws")
    ax.set_ylabel("Relative error (RMSE)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_component_var(table: pd.DataFrame):
    positions = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(positions - 0.2, table["weight"], width=0.38, color="lightgrey", label="Share of value")
    ax.bar(positions + 0.2, table["share_of_var"], width=0.38, color="#1f77b4", label="Share of VaR")
    ax.set_xticks(positions, [name.replace(" ", "\n") for name in table.index])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend()
    fig.tight_layout()
    return fig


def _plot_paths(ax, paths: pd.DataFrame, colors=("#1f77b4", "#757571")):
    for name, color in list(zip(paths, colors))[::-1]:
        ax.plot(paths[name], color=color, lw=1.2, label=name)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=8, loc="best")


def _plot_contributions(ax, table: pd.DataFrame):
    ordered = table.sort_values("weight")
    positions = np.arange(len(ordered))
    columns = [("share_of_es", "#d95f02", "Share of historical ES"), ("share_of_var", "#1f77b4", "Share of normal VaR"),
               ("weight", "lightgrey", "Weight")]
    for i, (column, color, label) in enumerate(columns):
        ax.barh(positions + 0.27 * (i - 1), ordered[column], height=0.24, color=color, label=label)
    ax.set_yticks(positions, ordered.index)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=8, loc="lower right")


def plot_growth_and_drawdowns(growth: pd.DataFrame, drawdown: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    _plot_paths(axes[0], growth)
    axes[0].set_yscale("log")
    axes[0].set_yticks([100, 200, 300, 400, 500], ["100", "200", "300", "400", "500"])
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Value (log scale)")
    _plot_paths(axes[1], drawdown)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_ylabel("Drawdown")
    fig.tight_layout()
    return fig


def plot_risk_contributions(tables: dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, len(tables), figsize=(5.5 * len(tables), 5), squeeze=False, sharex=True)
    for ax, (title, table) in zip(axes[0], tables.items()):
        _plot_contributions(ax, table)
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_alphas(table: pd.DataFrame):
    ordered = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(table) + 1))
    positions = np.arange(len(ordered))
    ax.hlines(positions, ordered["alpha_low"], ordered["alpha_high"], color="#1f77b4", lw=1.5)
    ax.plot(ordered["alpha"], positions, "o", color="#1f77b4", ms=6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(positions, ordered.index)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Annual alpha")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_overview(growth, drawdown, contributions, metrics: pd.DataFrame, model, confidence: float = 0.95):
    portfolio, market = metrics.columns
    low, high = model.interval("alpha", confidence)
    beta_low, beta_high = model.interval("beta", confidence)

    def against(name, form):
        return name, form.format(metrics.loc[name, portfolio]), f"{market}: {form.format(metrics.loc[name, market])}"

    interval = f"{confidence:.0%} interval"
    tiles = [
        against("Annual return", "{:.1%}"), against("Sharpe", "{:.2f}"), against("Sortino", "{:.2f}"),
        ("Alpha (annual)", f"{model.alpha:.1%}", f"{interval} {low:.1%} to {high:.1%}"),
        ("Beta", f"{model.beta:.2f}", f"{interval} {beta_low:.2f} to {beta_high:.2f}"),
        against("Maximum drawdown", "{:.1%}"), against("VaR historical 99%", "{:.2%}"), against("ES historical 99%", "{:.2%}"),
    ]
    fig = plt.figure(figsize=(12, 9))
    grid = fig.add_gridspec(4, 4, height_ratios=[0.42, 0.42, 1.7, 1.7], hspace=0.38, wspace=0.3)
    for i, (label, value, below) in enumerate(tiles):
        ax = fig.add_subplot(grid[i // 4, i % 4])
        ax.axis("off")
        ax.text(0, 1.0, label, fontsize=10, color="#5c5c58", va="top")
        ax.text(0, 0.62, value, fontsize=18, va="top")
        ax.text(0, -0.08, below, fontsize=8.5, color="#5c5c58", va="top")
    left, right = fig.add_subplot(grid[2, :]), fig.add_subplot(grid[3, :2])
    _plot_paths(left, growth)
    left.set_title("Growth of 100 dollars, dividends included")
    _plot_paths(right, drawdown)
    right.set_title("Drawdown")
    right.yaxis.set_major_formatter(PercentFormatter(1.0))
    right.tick_params(axis="x", labelsize=9)
    ax = fig.add_subplot(grid[3, 2:])
    _plot_contributions(ax, contributions)
    ax.set_title("Risk contributions at 99%")
    ax.tick_params(axis="y", labelsize=9)
    return fig


def _tail_axis(ax, tails):
    ticks = [level for level in (0.90, 0.95, 0.975, 0.99, 0.999, 0.9999) if 1.0 - level > 0.99 * tails[-1]]
    ax.set_xscale("log")
    ax.set_xlim(tails[0], tails[-1])
    ax.set_xticks([1.0 - level for level in ticks], [f"{100 * level:g}%" for level in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Level")


def plot_es_var_ratio(dofs: list[float]):
    tails = np.logspace(-1, -4, 200)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for dof, color in zip([*dofs, None], [*DOF_COLORS, COLORS["Variance-Covariance"]]):
        risks = [unit_risk(1.0 - tail, dof) for tail in tails]
        ax.plot(tails, [risk.es / risk.var for risk in risks], color=color, lw=1.6, label=distribution_name(dof))
        ax.axhline(1.0 if dof is None else dof / (dof - 1.0), color=color, ls="--", lw=0.9)
    ax.plot([], [], color="black", ls="--", lw=0.9, label="Limit")
    _tail_axis(ax, tails)
    ax.set_ylabel("ES / VaR")
    ax.legend(fontsize=8, ncols=2, loc="upper right")
    fig.tight_layout()
    return fig


def plot_fat_tail_effect(dofs: list[float]):
    tails = np.logspace(-1, -3, 200)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, measure in zip(axes, ("var", "es")):
        normal = np.array([getattr(unit_risk(1.0 - tail), measure) for tail in tails])
        for dof, color in zip(dofs, DOF_COLORS):
            values = np.array([getattr(unit_risk(1.0 - tail, dof), measure) for tail in tails])
            ax.plot(tails, values / normal, color=color, lw=1.6, label=distribution_name(dof))
        ax.axhline(1.0, color=COLORS["Variance-Covariance"], lw=1.2, label="Normal")
        _tail_axis(ax, tails)
        ax.set_title({"var": "VaR", "es": "ES"}[measure])
    axes[0].set_ylabel("Ratio to the normal")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def plot_basel_ratio(ratios: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for model in ratios:
        ax.plot(ratios[model], color=COLORS[model], lw=1.4, label=model)
    ax.set_ylabel("97.5% ES / 99% VaR")
    ax.legend(fontsize=8, ncols=2, loc="upper right")
    fig.tight_layout()
    return fig


def plot_es_backtest(table: pd.DataFrame):
    levels = table.index.unique("level")
    fig, axes = plt.subplots(1, len(levels), figsize=(12, 3.4), sharey=True)
    for ax, level in zip(axes, levels):
        rows = table.loc[level].iloc[::-1]
        positions = np.arange(len(rows))
        ax.barh(positions, rows["Z2_upper"] - rows["Z2_critical"], left=rows["Z2_critical"], height=0.34,
                color="lightgrey", label="90% range under the model")
        ax.scatter(rows["Z2"], positions, color=[COLORS[model] for model in rows.index], s=45, zorder=3)
        ax.scatter([], [], color="black", s=45, label="Observed")
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_yticks(positions, rows.index)
        ax.set_title(f"{100 * level:g}%")
        ax.set_xlabel("$Z_2$")
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig
