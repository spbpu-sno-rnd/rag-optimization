"""Generate publication-ready charts from benchmark JSON summaries and JSONL records."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def metric(summary: dict[str, Any], strategy: str, name: str, k: int) -> float | None:
    item = summary["metrics"][strategy]
    value = item.get(f"mean_{name}_at_{k}")
    if value is None and name == "document_recall":
        value = item.get("mean_evidence_recall_at_k")
    return value


def category_metric(
    summary: dict[str, Any],
    strategy: str,
    category: str,
    name: str,
    k: int,
) -> float | None:
    item = summary["metrics"][strategy].get("by_category", {}).get(category, {})
    value = item.get(f"mean_{name}_at_{k}")
    if value is None and name == "document_recall":
        value = item.get("mean_evidence_recall_at_k")
    return value


def set_publication_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })


def plot_category_quality(summaries: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not summaries:
        return None
    summary = summaries[0]
    k = summary.get("limit", 10)
    categories = ["single_hop", "multi_hop", "distractor", "unanswerable"]
    strategies = summary["strategies"]
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.8 / max(len(strategies), 1)
    for index, strategy in enumerate(strategies):
        values = [
            category_metric(summary, strategy, category, "document_recall", k)
            for category in categories
        ]
        positions = [
            position + (index - (len(strategies) - 1) / 2) * width
            for position in range(len(categories))
        ]
        bars = ax.bar(
            positions,
            [value if value is not None else 0 for value in values],
            width=width,
            label=strategy,
        )
        ax.bar_label(
            bars,
            labels=["n/a" if value is None else f"{value:.2f}" for value in values],
            padding=3,
            fontsize=8,
        )
    ax.set_xticks(range(len(categories)), categories)
    ax.set_ylabel(f"Mean document recall@{k}")
    ax.set_ylim(0, 1.05)
    ax.set_title("Retrieval quality by query category")
    ax.legend(title="Strategy")
    fig.tight_layout()
    path = output_dir / "category_document_recall.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_latency_quality(summaries: list[dict[str, Any]], output_dir: Path) -> Path | None:
    points = []
    for summary in summaries:
        k = summary.get("limit", 10)
        dataset = summary["dataset"]
        for strategy in summary["strategies"]:
            item = summary["metrics"][strategy]
            recall = metric(summary, strategy, "document_recall", k)
            latency = item.get("median_latency_ms")
            if isinstance(recall, (int, float)) and isinstance(latency, (int, float)):
                points.append((dataset, strategy, float(latency), float(recall), summary.get("query_count", 0)))
    if not points:
        return None

    fig, ax = plt.subplots(figsize=(9, 6))
    for strategy in sorted({point[1] for point in points}):
        selected = [point for point in points if point[1] == strategy]
        ax.scatter(
            [point[2] for point in selected],
            [point[3] for point in selected],
            s=[max(70, point[4] * 5) for point in selected],
            label=strategy,
            alpha=0.85,
        )
        for dataset, _, latency, recall, _ in selected:
            ax.annotate(dataset, (latency, recall), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Median retrieval latency, ms")
    ax.set_ylabel("Mean document recall")
    ax.set_ylim(0, 1.05)
    ax.set_title("Quality versus latency")
    ax.legend(title="Strategy")
    fig.tight_layout()
    path = output_dir / "quality_vs_latency.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_domain_heatmap(summaries: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not summaries:
        return None
    datasets = sorted({summary["dataset"] for summary in summaries})
    strategies = sorted({strategy for summary in summaries for strategy in summary["strategies"]})
    matrix = []
    annotations = []
    for dataset in datasets:
        matching = [summary for summary in summaries if summary["dataset"] == dataset]
        summary = matching[-1]
        k = summary.get("limit", 10)
        row = []
        annotation_row = []
        for strategy in strategies:
            value = metric(summary, strategy, "document_recall", k) if strategy in summary["strategies"] else None
            row.append(-1 if value is None else value)
            annotation_row.append("n/a" if value is None else f"{value:.2f}")
        matrix.append(row)
        annotations.append(annotation_row)

    fig, ax = plt.subplots(figsize=(10, max(4, len(datasets) * 0.8)))
    image = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(strategies)), strategies)
    ax.set_yticks(range(len(datasets)), datasets)
    for row in range(len(datasets)):
        for column in range(len(strategies)):
            ax.text(column, row, annotations[row][column], ha="center", va="center", fontsize=9)
    ax.set_title("Document recall by dataset")
    fig.colorbar(image, ax=ax, label="Mean document recall")
    fig.tight_layout()
    path = output_dir / "domain_heatmap.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fact_coverage(records: list[dict[str, Any]], k: int, output_dir: Path) -> Path | None:
    strategies = sorted({record["strategy"] for record in records})
    field = f"graph_fact_recall_at_{k}"
    distributions = []
    labels = []
    for strategy in strategies:
        values = []
        for record in records:
            if record["strategy"] != strategy or record.get("category") != "multi_hop":
                continue
            value = record.get(field)
            if value is None:
                value = record.get("fact_recall")
            if isinstance(value, (int, float)):
                values.append(float(value))
        if values:
            distributions.append(values)
            labels.append(strategy)
    if not distributions:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(distributions, tick_labels=labels, showmeans=True)
    ax.set_ylabel("Fact recall on multi-hop cases")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Fact coverage distribution")
    fig.tight_layout()
    path = output_dir / "multi_hop_fact_coverage.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_unanswerable_answer_summary(answer_summary: dict[str, Any] | None, output_dir: Path) -> Path | None:
    if not answer_summary:
        return None
    strategies = answer_summary["strategies"]
    refusal = []
    accuracy = []
    for strategy in strategies:
        item = answer_summary["metrics"][strategy]
        refusal.append(item.get("unanswerable_refusal_rate"))
        accuracy.append(item.get("answerability_decision_accuracy"))
    if not any(isinstance(value, (int, float)) for value in refusal + accuracy):
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    positions = range(len(strategies))
    width = 0.35
    ax.bar(
        [position - width / 2 for position in positions],
        [value if isinstance(value, (int, float)) else 0 for value in refusal],
        width,
        label="Unanswerable refusal rate",
    )
    ax.bar(
        [position + width / 2 for position in positions],
        [value if isinstance(value, (int, float)) else 0 for value in accuracy],
        width,
        label="Answerability decision accuracy",
    )
    ax.set_xticks(list(positions), strategies)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Abstention behavior on unanswerable cases")
    ax.legend()
    fig.tight_layout()
    path = output_dir / "unanswerable_abstention.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--results", nargs="*", type=Path, default=[])
    parser.add_argument("--answer-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark/results/plots"))
    args = parser.parse_args()

    summaries = [load_json(path) for path in args.summaries]
    records = [
        record
        for path in args.results
        for record in load_jsonl(path)
    ]
    answer_summary = load_json(args.answer_summary) if args.answer_summary else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_publication_style()

    generated = [
        path
        for path in (
            plot_category_quality(summaries, args.output_dir),
            plot_latency_quality(summaries, args.output_dir),
            plot_domain_heatmap(summaries, args.output_dir),
            plot_fact_coverage(records, summaries[0].get("limit", 10), args.output_dir),
            plot_unanswerable_answer_summary(answer_summary, args.output_dir),
        )
        if path is not None
    ]
    for path in generated:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
