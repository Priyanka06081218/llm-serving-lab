"""Draw the held-out latency chart from the committed Session B evidence.

    python scripts/make_chart.py

It reads evidence/session-b/decisions/verdicts_heldout_final.json, the file the verdicts were
made from, and writes docs/heldout_latency.png. Two panels: median time per output token (TPOT)
on the left, median time to first token (TTFT) on the right, each with its own y-axis.
Each point is the middle of the three seeds' run medians; the bar runs from the lowest to the
highest seed. Nothing is fitted or smoothed, and the chart shows no verdict: the verdicts and
the rule behind them are in FINDINGS.md (F-006).

summarize() is plain Python so the tests can check the numbers without matplotlib.
draw() imports matplotlib only when it is called.
"""
import argparse
import json
import os
import statistics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERDICTS = os.path.join(REPO, "evidence", "session-b", "decisions", "verdicts_heldout_final.json")
OUT = os.path.join(REPO, "docs", "heldout_latency.png")

LEVELS = ["light", "moderate", "heavy"]
METRICS = {"tpot": "median_tpot_ms", "ttft": "median_ttft_ms"}
SEEDS = 3

# Arm, legend label, colour, marker, line style. The colours are the first four slots of a
# colour-blind-checked palette, in fixed order. Marker and line style differ too, because
# K=3 and Dynamic SD lie almost on top of each other.
ARMS = [
    ("off", "No speculation", "#257de0", "o", "-"),
    ("k1", "Static K=1", "#f47230", "s", "-"),
    ("k3", "Static K=3", "#00b894", "o", "-"),
    ("dynamic", "Dynamic SD", "#f2a600", "D", "--"),
]
# Small sideways shift per arm inside each load, so bars do not hide each other.
# Only the x position moves; no measured value changes.
DODGE = {"off": -0.12, "k1": -0.04, "k3": 0.04, "dynamic": 0.12}


class ChartError(Exception):
    pass


def load(path):
    with open(path) as f:
        record = json.load(f)
    if record.get("workload") != "heldout" or not record.get("complete"):
        raise ChartError(f"{path} is not a complete held-out verdict file")
    return record


def summarize(runs):
    """Return {metric: {arm: {level: (low, middle, high)}}} from the verdict file's runs.

    Every arm needs exactly one run per seed at every load, or it stops.
    """
    groups = {}
    for run in runs:
        groups.setdefault((run["arm"], run["level"]), []).append(run)
    summary = {name: {} for name in METRICS}
    for arm, *_ in ARMS:
        for level in LEVELS:
            group = groups.get((arm, level), [])
            seeds = sorted(run["seed"] for run in group)
            if seeds != list(range(SEEDS)):
                raise ChartError(f"{arm} at {level}: expected seeds 0 to {SEEDS - 1}, found {seeds}")
            for name, key in METRICS.items():
                values = [run[key] for run in group]
                summary[name].setdefault(arm, {})[level] = (min(values), statistics.median(values), max(values))
    return summary


def draw(summary, rates, out_path):
    """Draw the two panels, save the PNG, and return the matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), dpi=150)
    panels = [("tpot", "Median time per output token (TPOT)", "ms per token"),
              ("ttft", "Median time to first token (TTFT)", "ms")]
    for ax, (name, title, ylabel) in zip(axes, panels):
        for arm, label, colour, marker, style in ARMS:
            xs = [i + DODGE[arm] for i in range(len(LEVELS))]
            low, mid, high = zip(*(summary[name][arm][level] for level in LEVELS))
            ax.errorbar(xs, mid, yerr=[[m - lo for m, lo in zip(mid, low)], [hi - m for m, hi in zip(mid, high)]],
                        color=colour, marker=marker, linestyle=style, linewidth=2, markersize=6,
                        elinewidth=1.2, capsize=3, label=label, gid=f"{name}:{arm}")
        ax.set_xticks(range(len(LEVELS)))
        ax.set_xticklabels([f"{level}\n{rates[level]} req/s" for level in LEVELS], color=text)
        ax.set_title(title, color=text, fontsize=10)
        ax.set_ylabel(ylabel, color=muted)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.08), ncol=len(ARMS),
               frameon=False, fontsize=9)
    fig.suptitle("Held-out workload (Session B): median latency by offered load", color=text, fontsize=12)
    fig.text(0.5, 0.015, "Points: median across 3 seeds; bars: min–max of the 3 run medians.\n"
             "One A40, vLLM 0.33.0, Qwen3-8B with its EAGLE-3 speculator. Verdicts and the rule behind them: "
             "FINDINGS.md, F-006.", ha="center", fontsize=8, color=muted, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.16, 1, 0.95))
    fig.savefig(out_path, metadata={"Software": None})
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verdicts", default=VERDICTS)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args(argv)
    record = load(args.verdicts)
    draw(summarize(record["runs"]), record["rates"], args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
