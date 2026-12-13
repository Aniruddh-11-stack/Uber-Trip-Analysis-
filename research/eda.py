"""Exploratory charts used in the main README.   python -m research.eda"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import load_panel

OUT = Path(__file__).parents[1] / "docs"
BLUE, ORANGE, INK, MUTED, GREY = "#257de0", "#f47230", "#191919", "#666666", "#c9c9c7"
RAMP = LinearSegmentedColormap.from_list("b", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
YEARS = {"uber2014": "April to September 2014", "uber2015": "January to June 2015"}
HOURS = ([0, 6, 12, 18, 23], ["12 am", "6 am", "12 pm", "6 pm", "11 pm"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GREY, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlelocation": "left", "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.axisbelow": True, "figure.facecolor": "white"})


def pair(height=3.6, **kw):
    fig, axes = plt.subplots(1, 2, figsize=(11, height), layout="constrained", **kw)
    fig.get_layout_engine().set(wspace=0.06)
    for ax, title in zip(axes, YEARS.values()):
        ax.set_title(title, pad=12)
    return fig, axes


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#ececea", linewidth=0.8)


def save(fig, name):
    fig.savefig(OUT / f"eda_{name}.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data = {n: load_panel(n) for n in YEARS}
    city = {n: pd.Series(Y.sum(1), idx) for n, (Y, idx, _, _) in data.items()}

    fig, axes = pair(sharey=True)
    for ax, c in zip(axes, city.values()):
        d = c.resample("D").sum() / 1000
        ax.plot(d.index, d, color=GREY, lw=1.2)
        ax.plot(d.index, d.rolling(7, center=True).mean(), color=BLUE, lw=2.5)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.set_ylim(0, 145); grid(ax)
    axes[0].set_ylabel("thousand pickups per day")
    axes[0].text(pd.Timestamp("2014-04-03"), 108, "Blue: 7-day average\nGrey: each day", color=MUTED, linespacing=1.5)
    d = city["uber2015"].resample("D").sum() / 1000
    day = pd.Timestamp("2015-01-27")
    axes[1].annotate("Blizzard, 27 Jan", (day, d[day]), (pd.Timestamp("2015-02-08"), 14), color=INK,
                     arrowprops=dict(arrowstyle="-", color=MUTED), va="center")
    save(fig, "growth")

    fig, axes = pair()
    for ax, c in zip(axes, city.values()):
        wk = c.index.day_of_week < 5
        for sel, colour, name in ((wk, BLUE, "Weekday"), (~wk, ORANGE, "Weekend")):
            p = c[sel].groupby(c.index.hour[sel]).mean()
            ax.plot(p.index, p, color=colour, lw=2.5, label=name)
        ax.set_xticks(*HOURS); ax.set_ylim(0, 1.18 * ax.get_ylim()[1]); grid(ax)
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.legend(frameon=False, loc="upper center", ncols=2, labelcolor=INK)
    axes[0].set_ylabel("average pickups per hour")
    save(fig, "daily_rhythm")

    fig, axes = pair(3.3)
    for ax, c in zip(axes, city.values()):
        g = c.groupby([c.index.day_of_week, c.index.hour]).mean().unstack()
        im = ax.pcolormesh(g, cmap=RAMP, edgecolor="white", linewidth=1)
        ax.set_xticks(np.array(HOURS[0]) + 0.5, HOURS[1]); ax.set_yticks(np.arange(7) + 0.5, DAYS)
        ax.invert_yaxis(); ax.spines[:].set_visible(False)
        cb = fig.colorbar(im, ax=ax, aspect=25, pad=0.02, format="{x:,.0f}"); cb.outline.set_visible(False)
    axes[1].figure.axes[-1].set_ylabel("average pickups per hour")
    save(fig, "weekly_heatmap")

    fig, axes = pair(3.0, sharex=True)
    for ax, (Y, _, z, _) in zip(axes, data.values()):
        s = pd.Series(Y.sum(0)).groupby(z.borough).sum().drop("EWR")
        s = (s / Y.sum() * 100).loc[["Staten Island", "Bronx", "Queens", "Brooklyn", "Manhattan"]]
        ax.barh(s.index, s, color=BLUE, height=0.62)
        for k, v in enumerate(s):
            ax.text(v + 1, k, f"{v:.1f}%" if v >= 0.1 else "under 0.1%", va="center", color=INK)
        ax.set_xlim(0, 92); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", labelcolor=INK)
    save(fig, "boroughs")

    fig, axes = pair(3.8, sharey=True)
    edges = [-1, 0.1, 0.5, 2, 10, 50, np.inf]
    names = ["under 0.1", "0.1–0.5", "0.5–2", "2–10", "10–50", "over 50"]
    for ax, (Y, *_) in zip(axes, data.values()):
        n = pd.cut(pd.Series(Y.mean(0)), edges, labels=names, right=False).value_counts()[names]
        ax.bar(names, n, width=0.72, color=[ORANGE] * 3 + [BLUE] * 3)
        for k, v in enumerate(n):
            ax.text(k, v + 1.2, v, ha="center", color=INK)
        ax.text(1, 104, f"{n[:3].sum()} of {n.sum()} zones are quiet", ha="center", weight="bold")
        ax.set_ylim(0, 112); ax.set_yticks([]); ax.set_xlabel("average pickups per hour")
    axes[0].set_ylabel("number of zones")
    save(fig, "quiet_zones")


if __name__ == "__main__":
    main()
