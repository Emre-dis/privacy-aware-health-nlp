from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "comparison_table.csv"
ASSETS = ROOT / "assets"


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    rows = list(csv.DictReader(RESULTS.open("r", encoding="utf-8")))
    labels = [row["pipeline_name"] for row in rows]
    usefulness = [float(row["clinical_usefulness_score"]) for row in rows]
    privacy = [float(row["privacy_safety_score"]) for row in rows]

    positions = range(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar([p - 0.18 for p in positions], usefulness, width=0.35, label="Clinical usefulness", color="#2f6f8f")
    ax.bar([p + 0.18 for p in positions], privacy, width=0.35, label="Privacy safety", color="#c86b4a")
    ax.set_xticks(list(positions), labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Pipeline Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS / "pipeline_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
