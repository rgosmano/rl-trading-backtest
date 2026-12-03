"""Figures for the results folder."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Colour follows the strategy, in every figure.
COLORS = {
    "RL agent (ensemble)": "#2a78d6",
    "Buy and hold": "#eb6834",
    "SMA 50/200": "#1baf7a",
    "12-month momentum": "#eda100",
    "Long only, equal risk": "#eb6834",   # plays the buy-and-hold role in the multi-asset run
    "RL agent, market-neutral": "#2a78d6",
    "Cross-sectional momentum": "#eda100",
    "Pairs portfolio": "#2a78d6",
    "Mismatched pairs (placebo)": "#eb6834",
    "No cointegration filter": "#1baf7a",
}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "ytick.major.size": 0, "xtick.major.size": 3,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    # Legends get an opaque surface-coloured box so gridlines do not run through the text.
    "legend.frameon": True, "legend.facecolor": SURFACE, "legend.edgecolor": SURFACE,
    "legend.framealpha": 1.0,
})


def _title(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, pad=24)
    ax.text(0, 1.0, subtitle, transform=ax.transAxes, va="bottom", ha="left",
            fontsize=9.5, color=INK_2, linespacing=1.3)


def _spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart (in log space) so end-of-line labels do not collide."""
    order = np.argsort(values)
    pos = np.log(np.asarray(values, dtype=float))
    for a, b in zip(order[:-1], order[1:]):
        if pos[b] - pos[a] < min_gap:
            pos[b] = pos[a] + min_gap
    return list(np.exp(pos))


def plot_equity(curves: dict[str, pd.Series], seed_curves: list[pd.Series], path: Path,
                subtitle: str, title: str = "Growth of $1, out of sample",
                thin_label: str = "Individual RL seeds") -> None:
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, s in enumerate(seed_curves):
        ax.plot(s.index, s.values, color=MUTED, lw=0.7, alpha=0.45, zorder=1,
                label=thin_label if i == 0 else None)
    for name, s in curves.items():
        ax.plot(s.index, s.values, color=COLORS[name], lw=2, zorder=3, label=name)
    ax.set_yscale("log")
    lo = min(s.min() for s in list(curves.values()) + seed_curves)
    hi = max(s.max() for s in list(curves.values()) + seed_curves)
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16) if lo * 0.9 <= t <= hi * 1.1]
    if len(ticks) > 6:
        ticks = [t for t in ticks if t in (0.25, 0.5, 1, 2, 4, 8, 16)]
    ax.set_yticks(ticks, [f"${t:g}" for t in ticks])
    ax.minorticks_off()

    ends = [s.iloc[-1] for s in curves.values()]
    y_lo, y_hi = ax.get_ylim()
    min_gap = 0.05 * (np.log(y_hi) - np.log(y_lo))  # about one line of text
    for (name, s), y in zip(curves.items(), _spread_labels(ends, min_gap)):
        ax.annotate(f"{name}  ${s.iloc[-1]:.2f}", xy=(s.index[-1], y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK,
                    annotation_clip=False)
        ax.plot([s.index[-1]], [s.iloc[-1]], "o", ms=5, color=COLORS[name],
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4, clip_on=False)
    first = next(iter(curves.values()))
    ax.set_xlim(first.index[0], first.index[-1])
    ax.legend(loc="upper left", fontsize=9, ncols=1)
    _title(ax, title, subtitle)
    fig.subplots_adjust(right=0.74, top=0.86)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_yearly(yearly: pd.DataFrame, path: Path, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(yearly))
    w = 0.36
    for k, name in enumerate(yearly.columns):
        ax.bar(x + (k - 0.5) * (w + 0.04), yearly[name] * 100, width=w, color=COLORS[name],
               label=name, zorder=3)
    ax.axhline(0, color=AXIS, lw=1, zorder=2)
    ax.set_xticks(x, [str(y) for y in yearly.index], fontsize=8.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower right", fontsize=9, ncols=2)
    _title(ax, "Return by calendar year", subtitle)
    fig.subplots_adjust(top=0.84)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_seeds_and_positions(seed_sharpes: pd.Series, refs: dict[str, float],
                             frac_long: pd.Series, frac_short: pd.Series,
                             path: Path, unit: str = "seeds",
                             right_title: str = "What the agents actually held") -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), width_ratios=[1, 1.9])

    # Left: one dot per seed, with the reference strategies as labelled lines.
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", visible=True)
    y = np.zeros(len(seed_sharpes))
    ax1.plot(seed_sharpes.values, y, "o", ms=9, color=MUTED, alpha=0.75,
             markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    ax1.text(seed_sharpes.mean(), -0.1, f"{len(seed_sharpes)} individual seeds",
             ha="center", va="top", fontsize=9, color=INK_2)
    # Reference strategies as labelled stems. Each label sits to the left of its
    # stem, and stems get taller from left to right, so a label always clears
    # the stems to its left.
    ordered = sorted(refs.items(), key=lambda kv: kv[1])
    for (name, value), top in zip(ordered, np.linspace(0.55, 0.8, len(ordered))):
        ax1.plot([value, value], [0.0, top], color=COLORS[name], lw=2, zorder=2)
        ax1.plot([value], [0.0], "o", ms=6, color=COLORS[name], markeredgecolor=SURFACE,
                 markeredgewidth=1.5, zorder=4)
        ax1.annotate(f"{name}  {value:.2f}", xy=(value, top), xytext=(-6, 0),
                     textcoords="offset points", ha="right", va="top", fontsize=9, color=INK)
    lo = min(seed_sharpes.min(), *refs.values())
    hi = max(seed_sharpes.max(), *refs.values())
    span = hi - lo
    ax1.set_xlim(lo - 0.75 * span - 0.05, hi + 0.2 * span + 0.05)  # room on the left for labels
    ax1.set_ylim(-0.3, 1.0)
    ax1.set_yticks([])
    ax1.set_xlabel("Out-of-sample Sharpe ratio")
    _title(ax1, "Same code, different random seed",
           "Each dot is one full walk-forward run.")

    # Right: how the seeds were positioned through time.
    ax2.fill_between(frac_long.index, 0, frac_long.values * 100, color="#2a78d6", lw=0,
                     label=f"Share of {unit} long", zorder=3)
    ax2.fill_between(frac_short.index, 0, -frac_short.values * 100, color="#e34948", lw=0,
                     label=f"Share of {unit} short", zorder=3)
    ax2.axhline(0, color=AXIS, lw=1, zorder=4)
    ax2.set_ylim(-105, 105)
    ax2.set_yticks([-100, -50, 0, 50, 100], ["100%", "50%", "0", "50%", "100%"])
    ax2.set_xlim(frac_long.index[0], frac_long.index[-1])
    ax2.legend(loc="lower right", fontsize=9, ncols=2)
    _title(ax2, right_title,
           "21-day average. Up = long, down = short, gap = flat.")
    fig.subplots_adjust(top=0.82, wspace=0.14, left=0.04, right=0.98, bottom=0.14)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_paper(net: pd.DataFrame, first_live: pd.Timestamp | None, path: Path) -> None:
    """Cumulative return over cash of the paper account against the passive benchmark."""
    cum = ((1 + net).cumprod() - 1) * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in cum.columns:
        ax.plot(cum.index, cum[name], color=COLORS[name], lw=2, label=name, zorder=3)
        ax.plot([cum.index[-1]], [cum[name].iloc[-1]], "o", ms=5, color=COLORS[name],
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4, clip_on=False)
    lo, hi = ax.get_ylim()
    ends = sorted(cum.columns, key=lambda n: cum[n].iloc[-1])
    ys = [cum[n].iloc[-1] for n in ends]
    if len(ys) == 2 and ys[1] - ys[0] < 0.06 * (hi - lo):      # keep the two end labels apart
        mid = (ys[0] + ys[1]) / 2
        ys = [mid - 0.03 * (hi - lo), mid + 0.03 * (hi - lo)]
    for name, y in zip(ends, ys):
        ax.annotate(f"{name}  {cum[name].iloc[-1]:+.1f}%", xy=(cum.index[-1], y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK, annotation_clip=False)
    ax.axhline(0, color=AXIS, lw=1, zorder=2)
    if first_live is not None:
        ax.axvline(first_live, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.annotate("live record starts", xy=(first_live, hi), xytext=(-6, -4), textcoords="offset points",
                    ha="right", va="top", fontsize=9, color=INK_2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    ax.set_xlim(cum.index[0], cum.index[-1])
    ax.legend(loc="upper left", fontsize=9)
    _title(ax, "Paper account: return above cash",
           "Version 2 agent, models frozen at the end of the previous year. After 2 bp costs.")
    fig.subplots_adjust(right=0.76, top=0.86)
    fig.savefig(path, dpi=160)
    plt.close(fig)
