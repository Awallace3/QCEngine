"""Figures from analyze.py output: figures.py DIR (holds summary.json and records.csv) [--label TEXT].  Writes PNGs into DIR."""
import argparse, csv, json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#8e5bd9"}
NAME = {"A": "A  fresh process", "B": "B  persistent + subprocess", "C": "C  persistent + in-process", "D": "D  as C, worker recycled", "E": "E  as C, patched Psi4"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 160, "savefig.bbox": "tight"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    S = json.load(open(a.dir / "summary.json"))
    rows = [r for r in csv.DictReader(open(a.dir / "records.csv")) if r["counted"] == "True"]
    arms = {(s["rep"], s["arm"]): s for s in S["arms"]}
    reps = sorted({r for r, _ in arms if not r.startswith("pre")}) or sorted({r for r, _ in arms})
    title = lambda rep: f"Replicate {rep}: " + ", ".join(sorted({s["gpu"].replace("NVIDIA ", "") for (r, _), s in arms.items() if r == rep}))
    done = lambda fig, name, text: (fig.suptitle(text + (f"  [{a.label}]" if a.label else ""), x=0.01, ha="left", fontsize=12), fig.savefig(a.dir / name), plt.close(fig))

    fig, axes = plt.subplots(1, len(reps), figsize=(4.6 * len(reps), 3.8), sharey=True, squeeze=False, layout="constrained")
    for ax, rep in zip(axes[0], reps):
        ends = {}
        for arm in "ABCDE":
            t = sorted(float(r["t_end"]) for r in rows if r["rep"] == rep and r["arm"] == arm)
            if t:
                w = arms[rep, arm]["window"]
                ax.step([0, *t, w], [0, *range(1, len(t) + 1), len(t)], where="post", color=COLOR[arm], lw=2, label=NAME[arm])
                ends.setdefault(len(t), []).append(arm)
        for n, who in ends.items():   # arms with equal counts share one label
            ax.annotate(f"{', '.join(who)}: {n}", (w, n), xytext=(4, 0), textcoords="offset points", va="center", annotation_clip=False)
        ax.set_title(title(rep), loc="left", fontsize=10)
        ax.set_xlabel("seconds since manager launch")
        ax.set_ylim(0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0][0].set_ylabel("dimers completed")
    axes[0][0].legend(frameon=False, loc="upper left")
    done(fig, "completed_vs_time.png", "Dimers completed within the fixed window")

    cmps = [("B", "A"), ("C", "A")]
    fig, axes = plt.subplots(1, len(reps), figsize=(4.6 * len(reps), 3.8), sharey=True, squeeze=False, layout="constrained")
    for ax, rep in zip(axes[0], reps):
        wall = {arm: {r["ordinal"]: float(r["wall"]) for r in rows if r["rep"] == rep and r["arm"] == arm} for arm in "ABCDE"}
        for x, ref in cmps:
            o = sorted(set(wall[x]) & set(wall[ref]))
            if o:
                ax.scatter([wall[ref][i] for i in o], [wall[ref][i] - wall[x][i] for i in o], s=22, color=COLOR[x], edgecolor="white", lw=0.6, label=f"{x} vs {ref}")
        lim = np.array([0, max([*wall["A"].values(), 1]) * 1.05])
        ax.plot(lim, lim / 6, color=MUTED, lw=1, ls="--")
        ax.annotate("1.20x", (lim[1], lim[1] / 6), fontsize=9, color=MUTED, xytext=(4, 0), textcoords="offset points", va="center", annotation_clip=False)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlim(0, lim[1])
        ax.set_title(title(rep), loc="left", fontsize=10)
        ax.set_xlabel("time per dimer in arm A, s")
    axes[0][0].set_ylabel("time saved on the same dimer, s")
    axes[0][0].legend(frameon=False)
    done(fig, "saving_per_dimer.png", "Time saved per dimer; points above the dashed line are more than 1.20x faster")

    fig, axes = plt.subplots(len(reps), 3, figsize=(12, 3.2 * len(reps)), squeeze=False, layout="constrained")
    for line, rep in zip(axes, reps):
        for arm in "BCDE":
            if (rep, arm) not in arms:
                continue
            x = [r for r in rows if r["rep"] == rep and r["arm"] == arm]
            pos = [int(r["pos"]) for r in x]
            line[0].plot(pos, [int(r["child_rss_kib"] or 0) / 1024**2 for r in x], color=COLOR[arm], lw=2, label=NAME[arm])
            if arm in "CE":
                g = arms[rep, arm]["gpu_floor_mib_at"]
                line[1].plot([p for p, _ in g], [m / 1024 for _, m in g], color=COLOR[arm], lw=2)
            elif arm == "D" and any(r["gpu_held_mib"] for r in x):
                line[1].plot(pos, [float(r["gpu_held_mib"] or "nan") / 1024 for r in x], color=COLOR[arm], lw=2)
            line[2].plot(pos, [float(r["scratch_bytes"] or 0) / 1e9 for r in x], color=COLOR[arm], lw=2)
        for ax, t in zip(line, ("worker RAM (RSS), GiB", "GPU memory held between dimers, GiB", "scratch left behind, GB")):
            ax.set_title(t, loc="left", fontsize=10)
            ax.set_xlabel("dimers served")
            ax.set_ylim(0)
        line[0].set_ylabel(title(rep))
        line[0].legend(frameon=False, loc="center right")
    done(fig, "memory_growth.png", "What a persistent worker accumulates")


main()
