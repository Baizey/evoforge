# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.9"]
# ///
"""Plot one HIFF population: uv run tools/plot.py samples.csv plots --seed 0 --run evolving"""

import argparse
import csv
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BACKGROUND, PANEL, GRID = "#0c1320", "#131f30", "#2c3c50"
INK, MUTED = "#f1f5fb", "#b5c5d9"
TEAL, BAND, GOLD = "#61efd6", "#21565d", "#ffbf63"
SPEND = "Evaluations (founders + births)"
GROUPS = {
    "Mating & crossover": {
        "parents": "Solution parents",
        "parameter_parents": "Meta parents",
        "tournament": "Mate tournament",
        "splits": "Split count",
        "switch": "Switch probability",
        "donor_bias": "Donor bias",
    },
    "Mutation": {
        "strength": "Mutation strength",
        "tail": "Power-law probability",
        "beta": "Power-law exponent β",
    },
    "Transmission": {
        "independent": "Independent draws",
        "blend": "Family blend",
        "parameter_bias": "Parameter bias",
        "parameter_rate": "Meta-mutation rate",
        "parameter_step": "Meta-mutation step",
    },
}


def load(path, run, seed, through):
    metrics = {key: [] for group in GROUPS.values() for key in group}
    metrics["fitness"] = []
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if through is not None and int(row["generation"]) > through:
                continue
            if row["run"] == run and int(row["seed"]) == seed and row["metric"] in metrics:
                metrics[row["metric"]].append(row)
    if not any(metrics.values()):
        raise ValueError(f"no samples for run {run!r}, seed {seed} in {path}")
    for key, rows in metrics.items():
        if not rows:
            raise ValueError(f"missing {key} samples for run {run!r}, seed {seed}")
        rows.sort(key=lambda row: int(row["generation"]))
    return metrics


def values(rows, key):
    return [float(row[key] or "nan") for row in rows]


def chart(ax, evaluations):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.xaxis.set_major_formatter("{x:,.0f}")
    if len(evaluations) == 1:
        ax.set_xticks(evaluations)
    ax.margins(x=0.02, y=0.09)

    # Fixed settings can differ from their population mean by roundoff.
    low, high = ax.dataLim.intervaly
    if isclose(low, high, abs_tol=1e-12):
        pad = max(abs(low) * 0.05, 0.01)
        ax.set_ylim(low - pad, high + pad)
        ax.set_yticks([low], [f"{low:g}"])
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def population(ax, rows, x):
    low, high = values(rows, "p10"), values(rows, "p90")
    ax.fill_between(x, low, high, color=BAND, label="P10–P90")
    if len(x) == 1:
        ax.vlines(x, low, high, color=BAND, linewidth=8)
    ax.plot(x, values(rows, "mean"), color=TEAL, linewidth=2, label="Population mean",
            marker="o" if len(x) == 1 else None)


def heading(fig, title, context):
    y = 1 - 0.42 / fig.get_figheight()
    fig.text(0.06, y, f"HIFF  /  {title}", fontsize=20, weight="bold", va="center")
    fig.text(0.94, y, context, fontsize=12, ha="right", va="center", color=MUTED)


def fitness(rows, context):
    fig, (score, delta) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[2.5, 1])
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.1, hspace=0.38)
    heading(fig, "Fitness", context)
    x = values(rows, "evaluations")
    marker = "o" if len(x) == 1 else None
    population(score, rows, x)
    score.plot(x, values(rows, "max"), color=INK, lw=2.3, marker=marker, label="Current maximum")
    score.plot(x, values(rows, "record"), color=GOLD, lw=1.8, ls="--", marker=marker,
               markersize=4, label="All-time record")
    score.set_ylabel("Fitness")
    score.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=4)

    # These are logged one-generation changes, even when sampling is sparse.
    delta.set_title("Change from previous generation", loc="left", pad=12)
    delta.axhline(0, color="#98aaba", lw=1)
    for key, color, label in [("delta_best", INK, "Maximum"), ("delta_mean", TEAL, "Mean")]:
        delta.plot(x, values(rows, key), color=color, lw=1.4, marker=".", ms=4, label=label)
    delta.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncols=2, borderaxespad=0)
    delta.set_ylabel("Δ fitness")
    delta.set_xlabel(SPEND, labelpad=8)
    chart(score, x)
    chart(delta, x)
    return fig


def parameters(metrics, context):
    count = sum(map(len, GROUPS.values()))
    height = 1.8 * count + 1.5
    fig, axes = plt.subplots(count, 1, figsize=(11, height), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=1 - 1.35 / height,
                        bottom=0.7 / height, hspace=0.55)
    heading(fig, "Parameters", context)
    panels = iter(axes)
    for name, group in GROUPS.items():
        for key, label in group.items():
            ax = next(panels)
            rows = metrics[key]
            x = values(rows, "evaluations")
            population(ax, rows, x)
            chart(ax, x)
            ax.set_title(label, loc="left", pad=7)
            ax.set_title(name, loc="right", color=MUTED, fontsize=9, weight="normal", pad=7)
        ax.tick_params(labelbottom=True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center",
               bbox_to_anchor=(0.5, 1 - 0.83 / height), ncols=2)
    axes[-1].set_xlabel(SPEND, labelpad=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", choices=("fixed", "resampled", "evolving", "shared"), default="evolving")
    parser.add_argument("--through", type=int, help="last generation to include")
    args = parser.parse_args()
    try:
        metrics = load(args.csv_path, args.run, args.seed, args.through)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    plt.rcParams.update({
        "figure.facecolor": BACKGROUND, "axes.facecolor": PANEL,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.titlesize": 11,
        "axes.titleweight": "bold", "legend.frameon": False,
        "axes.formatter.useoffset": False, "savefig.dpi": 160,
    })
    size = metrics["fitness"][0]["population"]
    context = f"{args.run}    /    seed {args.seed}    /    μ = {size}"
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, fig in [("fitness", fitness(metrics["fitness"], context)),
                      ("parameters", parameters(metrics, context))]:
        fig.savefig(args.output_directory / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
