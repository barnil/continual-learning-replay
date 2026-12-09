"""
Makes the report figures and tables from the saved runs.

Reads every runs/*.json under the given results folders (Colab and Kaggle
results can be combined), keeps only experience-replay runs (names ending
"_er"), and writes figures + tables into --out.

Usage:
    python plots.py results_cifar results_tiny --out figures

Outputs per dataset (e.g. figures/cifar100_...):
    _acc_per_task_b<B>.png   average accuracy after each task, one line per method
    _budget_vs_acc.png       final average accuracy vs memory budget
    _budget_vs_forgetting.png
    _final_task_acc_b<B>.png accuracy on each task at the end (shows recency bias)
    _selection_time.png      time spent selecting memory, per method
    _results_table.csv / .md mean +- std over seeds
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

METHODS = ["none", "random", "balanced", "herding", "kcenter", "facility", "joint"]
LABELS = {"none": "No replay", "random": "Random (reservoir)",
          "balanced": "Class-balanced", "herding": "Herding (iCaRL)",
          "kcenter": "Diversity / k-center", "facility": "Facility location (ours)",
          "joint": "Joint (upper bound)"}
COLORS = {"none": "#9e9e9e", "random": "#4e79a7", "balanced": "#59a14f",
          "herding": "#f28e2b", "kcenter": "#e15759", "facility": "#b07aa1",
          "joint": "#000000"}
NAMES = {"cifar100": "CIFAR-100", "tinyimagenet": "Tiny ImageNet"}

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def load_runs(folders):
    runs, seen = [], set()
    for folder in folders:
        for path in glob.glob(os.path.join(folder, "**", "runs", "*.json"), recursive=True):
            with open(path) as f:
                r = json.load(f)
            if not r["run"].endswith("_er") or r["run"] in seen:
                continue
            seen.add(r["run"])
            # recompute from the accuracy matrix (older train.py versions
            # reported joint accuracy as a sum, not a mean)
            r["final_avg_acc"] = float(np.mean(r["acc_matrix"][-1]))
            runs.append(r)
    return runs


def mean_std(values):
    a = np.array(values, dtype=float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def avg_curve(r):
    """Average accuracy over seen tasks after each task."""
    return [np.mean(row) for row in r["acc_matrix"]]


def plot_acc_per_task(runs, budget, dataset, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in METHODS:
        group = [r for r in runs if r["strategy"] == m and (r["budget"] == budget or m in ("none",))]
        if not group or m == "joint":
            continue
        curves = np.array([avg_curve(r) for r in group])
        x = np.arange(1, curves.shape[1] + 1)
        mu = curves.mean(0)
        ax.plot(x, mu, marker="o", ms=3, color=COLORS[m], label=LABELS[m])
        if len(group) > 1:
            ax.fill_between(x, curves.min(0), curves.max(0), color=COLORS[m], alpha=0.15)
    joint = [r for r in runs if r["strategy"] == "joint"]
    if joint:
        ax.axhline(np.mean([r["final_avg_acc"] for r in joint]), ls="--", color="black",
                   lw=1, label=LABELS["joint"])
    ax.set_xlabel("Tasks learned")
    ax.set_ylabel("Average accuracy on seen tasks (%)")
    ax.set_title(f"{NAMES.get(dataset, dataset)}: accuracy during training (memory {budget})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_budget(runs, dataset, metric, ylabel, out):
    budgets = sorted({r["budget"] for r in runs if r["budget"] > 0})
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in ["random", "balanced", "herding", "kcenter", "facility"]:
        mus, sds, xs = [], [], []
        for b in budgets:
            vals = [r[metric] for r in runs if r["strategy"] == m and r["budget"] == b]
            if vals:
                mu, sd = mean_std(vals)
                xs.append(b), mus.append(mu), sds.append(sd)
        if xs:
            ax.errorbar(xs, mus, yerr=sds, marker="o", capsize=3, color=COLORS[m], label=LABELS[m])
    for m in ("none", "joint"):
        vals = [r[metric] for r in runs if r["strategy"] == m]
        if vals:
            ax.axhline(np.mean(vals), ls=":" if m == "none" else "--", color=COLORS[m],
                       lw=1, label=LABELS[m])
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Memory budget (images, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{NAMES.get(dataset, dataset)}: {ylabel.split(' (')[0].lower()} vs memory")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_final_task_acc(runs, budget, dataset, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    methods = [m for m in METHODS if m != "joint" and any(
        r["strategy"] == m and (r["budget"] == budget or m == "none") for r in runs)]
    width = 0.8 / max(len(methods), 1)
    for i, m in enumerate(methods):
        group = [r for r in runs if r["strategy"] == m and (r["budget"] == budget or m == "none")]
        final = np.array([r["acc_matrix"][-1] for r in group]).mean(0)
        x = np.arange(1, len(final) + 1) + (i - (len(methods) - 1) / 2) * width
        ax.bar(x, final, width, color=COLORS[m], label=LABELS[m])
    ax.set_xlabel("Task")
    ax.set_ylabel("Final accuracy on task (%)")
    ax.set_title(f"{NAMES.get(dataset, dataset)}: accuracy per task after all training (memory {budget})")
    ax.set_xticks(range(1, len(final) + 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_selection_time(runs, dataset, out):
    budgets = sorted({r["budget"] for r in runs if r["budget"] > 0})
    methods = [m for m in ["random", "balanced", "herding", "kcenter", "facility"]
               if any(r["strategy"] == m for r in runs)]
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = [np.mean([r["selection_time_s"] for r in runs if r["strategy"] == m and r["budget"] == b] or [0])
                for b in budgets]
        x = np.arange(len(budgets)) + (i - (len(methods) - 1) / 2) * width
        ax.bar(x, vals, width, color=COLORS[m], label=LABELS[m])
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Memory budget (images)")
    ax.set_ylabel("Total selection time per run (s)")
    ax.set_title(f"{NAMES.get(dataset, dataset)}: cost of memory selection")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def results_table(runs, dataset, out_prefix):
    rows = []
    groups = defaultdict(list)
    for r in runs:
        groups[(r["strategy"], r["budget"])].append(r)
    order = {m: i for i, m in enumerate(METHODS)}
    for (m, b), g in sorted(groups.items(), key=lambda kv: (kv[0][1], order.get(kv[0][0], 99))):
        acc = mean_std([r["final_avg_acc"] for r in g])
        fgt = mean_std([r["avg_forgetting"] for r in g])
        last = mean_std([r["last_task_acc"] for r in g])
        sel = np.mean([r["selection_time_s"] for r in g])
        rows.append([LABELS.get(m, m), b if b else "-", len(g),
                     f"{acc[0]:.2f} ± {acc[1]:.2f}", f"{fgt[0]:.2f} ± {fgt[1]:.2f}",
                     f"{last[0]:.2f} ± {last[1]:.2f}", f"{sel:.1f}"])
    header = ["Method", "Memory", "Seeds", "Final avg acc (%)", "Avg forgetting (pts)",
              "Last-task acc (%)", "Selection time (s)"]
    with open(out_prefix + "_results_table.csv", "w") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(str(c) for c in row) + "\n")
    with open(out_prefix + "_results_table.md", "w") as f:
        f.write(f"### {NAMES.get(dataset, dataset)}\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for row in rows:
            f.write("| " + " | ".join(str(c) for c in row) + " |\n")
    return header, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", help="results folders (e.g. results_cifar results_tiny)")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = load_runs(args.folders)
    if not runs:
        print("No experience-replay runs (names ending _er) found.")
        return
    for dataset in sorted({r["dataset"] for r in runs}):
        dr = [r for r in runs if r["dataset"] == dataset]
        pre = os.path.join(args.out, dataset)
        budgets = sorted({r["budget"] for r in dr if r["budget"] > 0})
        for b in budgets:
            plot_acc_per_task(dr, b, dataset, f"{pre}_acc_per_task_b{b}.png")
            plot_final_task_acc(dr, b, dataset, f"{pre}_final_task_acc_b{b}.png")
        if budgets:
            plot_budget(dr, dataset, "final_avg_acc", "Final average accuracy (%)",
                        f"{pre}_budget_vs_acc.png")
            plot_budget(dr, dataset, "avg_forgetting", "Average forgetting (points)",
                        f"{pre}_budget_vs_forgetting.png")
            plot_selection_time(dr, dataset, f"{pre}_selection_time.png")
        header, rows = results_table(dr, dataset, pre)
        print(f"\n{NAMES.get(dataset, dataset)} ({len(dr)} runs)")
        widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
        for row in [header] + rows:
            print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))
    print(f"\nFigures and tables saved in {args.out}/")


if __name__ == "__main__":
    main()
