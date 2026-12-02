"""Render figures from an evaluation run without rerunning model calls."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def table(file: Path) -> list[dict]:
    if not file.exists():
        return []
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    args = parser.parse_args()
    if args.run is None:
        runs = list(RESULTS.glob("*/summary.csv"))
        if not runs:
            parser.error("Run evaluate.py first.")
        args.run = max(runs, key=lambda p: p.stat().st_mtime).parent
    rows = table(args.run / "summary.csv")
    if not rows:
        parser.error("This run has no summary.csv.")
    metadata = json.loads((args.run / "parameters.json").read_text(encoding="utf-8"))
    embedding, _, revision = metadata["embedding"].partition("@")
    if revision:
        embedding = f"{embedding}@{revision[:8]}"
    suffix = f"{metadata['backend'].upper()} | {embedding} | {metadata['status']}"
    figures = args.run / "figures"
    figures.mkdir(exist_ok=True)

    def bars(filename: str, title: str, metrics: list[tuple[str, str]], rates: bool):
        if not any(row[k] for row in rows for k, _ in metrics):
            return
        fig, ax = plt.subplots(figsize=(max(7, len(rows) * 0.85), 4.25), layout="constrained")
        width = 0.75 / len(metrics)
        for index, (key, label) in enumerate(metrics):
            points = [(i + (index - (len(metrics) - 1) / 2) * width, float(row[key]), row[f"{key}_repeat_sd"])
                      for i, row in enumerate(rows) if row[key]]
            if points:
                x, y, yerr = zip(*points)
                ax.bar(x, y, width, label=label, yerr=[float(value or 0) for value in yerr], capsize=2)
        ax.set_xticks(range(len(rows)), [row["method"] for row in rows], rotation=28, ha="right")
        if rates:
            ax.set_ylim(0, 1.08)
        ax.set_title(f"{title}\n{suffix}", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        if len(metrics) > 1:
            ax.legend(loc="best")
        fig.savefig(figures / filename, dpi=145)
        plt.close(fig)

    bars("memory.png", "Memory and evidence retrieval",
         [("memory_accuracy", "Fact accuracy"), ("recall_at_k", "Recall@K"), ("mrr", "MRR")], True)
    bars("consistency.png", "State and generated text consistency",
         [("state_consistency", "State"), ("text_consistency", "Text")], True)
    bars("actions.png", "Action outcomes",
         [("illegal_acceptance", "Illegal acceptance"), ("legal_completion", "Legal completion"),
          ("task_completion", "Campaign completion")], True)
    bars("latency.png", "Mean turn latency (ms)", [("latency_ms", "Latency")], False)
    bars("tokens.png", "Mean tokens per turn", [("input_tokens", "Input"), ("output_tokens", "Output")], False)
    bars("repair.png", "Repair and privacy",
         [("repair_success", "Repair success"), ("private_leak", "Private-text leak")], True)

    lengths = table(args.run / "by_length.csv")
    if lengths:
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for method in sorted({row["method"] for row in lengths}):
            points = [(int(row["history_turns"]), float(row["memory_accuracy"]))
                      for row in lengths if row["method"] == method and row["memory_accuracy"]]
            if points:
                x, y = zip(*sorted(points))
                ax.plot(x, y, marker="o", label=method)
        ax.set(title=f"Fact accuracy over history length\n{suffix}", xlabel="Prior turns", ylabel="Accuracy", ylim=(0, 1.08))
        if ax.lines:
            ax.legend(ncols=2)
        ax.grid(alpha=0.25)
        fig.savefig(figures / "length.png", dpi=145)
        plt.close(fig)
    print(figures)


if __name__ == "__main__":
    main()
