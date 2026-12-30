"""usage: python plot.py evidence.json figure.png"""
import json, statistics, sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
plt.rcParams.update(
    {"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT}
)
data = json.load(open(sys.argv[1]))
sizes = [1, 2, 4, 8, 16, 32]


def runs(arm):
    return [r for r in data["runs"] if r["program"] == "orb" and r["arm"] == arm]


def rates(arm):
    return [r["n"] / r["seconds"] for r in runs(arm)]


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), dpi=160)
panels = [
    (left, [runs(n)[0]["model_calls"] for n in sizes], None, "Model calls for 32 molecules", 32, "{:.0f}"),
    (
        right,
        [statistics.median(rates(n)) for n in sizes],
        [rates(n) for n in sizes],
        "Throughput (molecules / s)",
        statistics.median(rates("compute")),
        "{:.0f}",
    ),
]
for ax, ys, spread, title, base, fmt in panels:
    if spread:
        err = [[y - min(s) for y, s in zip(ys, spread)], [max(s) - y for y, s in zip(ys, spread)]]
        ax.errorbar(sizes, ys, yerr=err, fmt="none", ecolor=BLUE, elinewidth=1.5, capsize=4, zorder=3)
    ax.axhline(base, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=2)
    ax.plot(sizes, ys, color=BLUE, lw=2, marker="o", ms=9, mec="white", mew=2, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set_xlabel("Largest batch allowed (max_batch_size)")
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=10)
    ax.set_ylim(0, 1.2 * max(max(ys), base))
    ax.set_xlim(0.85, 40)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.annotate(
        f"baseline: loop over compute(), {fmt.format(base)}",
        (38, base),
        xytext=(0, -6 if spread else 6),
        textcoords="offset points",
        ha="right",
        va="top" if spread else "bottom",
        color=SOFT,
        fontsize=10,
    )
    tops = [max(s) for s in spread] if spread else ys
    for n, y, top in zip(sizes, ys, tops):
        if n in ((8, 16, 32) if spread else (2, 4, 8, 16, 32)):
            ax.annotate(
                fmt.format(y),
                (n, top),
                xytext=(0, 6 if spread else 12),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=10,
            )
fig.tight_layout(w_pad=3)
fig.savefig(sys.argv[2], facecolor="white")
