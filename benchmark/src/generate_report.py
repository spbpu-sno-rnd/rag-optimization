"""Build a comparative benchmark report from retrieval and optional answer summaries."""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"results JSONL does not exist: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"summary JSON does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"summary must be a JSON object: {path}")
    return value


def paired_values(
    records: Iterable[dict[str, Any]],
    baseline: str,
    candidate: str,
    metric: str,
) -> list[tuple[float, float]]:
    grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for record in records:
        iteration = record.get("iteration", 0)
        key = (str(record["case_id"]), int(iteration))
        grouped.setdefault(key, {})[record["strategy"]] = record

    pairs = []
    for variants in grouped.values():
        if baseline not in variants or candidate not in variants:
            continue
        left = record_metric_value(variants[baseline], metric)
        right = record_metric_value(variants[candidate], metric)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            pairs.append((float(left), float(right)))
    return pairs


def record_metric_value(record: dict[str, Any], metric: str) -> Any:
    if metric.startswith("document_recall_at_"):
        return record.get(metric, record.get("evidence_recall_at_k"))
    if metric.startswith("document_mrr_at_"):
        return record.get(metric)
    if metric.startswith("graph_fact_recall_at_"):
        return record.get(metric, record.get("fact_recall"))
    return record.get(metric)


def summary_metric_value(item: dict[str, Any], metric: str) -> Any:
    if metric.startswith("mean_document_recall_at_"):
        return item.get(metric, item.get("mean_evidence_recall_at_k"))
    if metric.startswith("mean_document_mrr_at_"):
        return item.get(metric)
    if metric.startswith("mean_graph_fact_recall_at_"):
        return item.get(metric, item.get("mean_fact_recall"))
    return item.get(metric)


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_difference(
    pairs: list[tuple[float, float]],
    repetitions: int,
    seed: int,
) -> tuple[float, float, float] | None:
    if not pairs:
        return None
    rng = random.Random(seed)
    differences = []
    for _ in range(repetitions):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        differences.append(statistics.mean(right - left for left, right in sample))
    mean_difference = statistics.mean(right - left for left, right in pairs)
    return mean_difference, percentile(differences, 0.025), percentile(differences, 0.975)


def format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def generate_report(
    retrieval_summary: dict[str, Any],
    retrieval_records: list[dict[str, Any]],
    answer_summary: dict[str, Any] | None,
    baseline: str,
    bootstrap_repetitions: int,
    seed: int,
    quality_gain: float,
    latency_increase_limit: float,
) -> str:
    strategies = retrieval_summary["strategies"]
    candidates = [strategy for strategy in strategies if strategy != baseline]
    lines = [
        "# Итоговый сравнительный отчёт",
        "",
        "## Условия и предварительно заданный критерий",
        "",
        f"- Датасет: `{retrieval_summary.get('dataset', 'unknown')}`.",
        f"- Split: `{retrieval_summary.get('split', 'unknown')}`.",
        f"- Запросов: {retrieval_summary.get('query_count', 0)}.",
        f"- Повторений: {retrieval_summary.get('repeat', 1)}.",
        f"- Baseline: `{baseline}`.",
        f"- Парный bootstrap: {bootstrap_repetitions} выборок, seed={seed}, 95% интервалы.",
        f"- Критерий окупаемости установлен до просмотра: прирост retrieval-метрики не менее {quality_gain:.1%} абсолютных пунктов и прирост медианной задержки не более {latency_increase_limit:.1%}.",
        "",
        "> Критерий относится к retrieval. Генеративный прирост рассматривается отдельно и только при наличии реального answer-run.",
        "",
        "## Сводка retrieval",
        "",
        "| Strategy | N | Errors | Partial | document recall@k | document MRR@k | fact recall@k | median latency ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    metrics = retrieval_summary["metrics"]
    k = retrieval_summary.get("limit", 10)
    for strategy in strategies:
        item = metrics[strategy]
        recall = summary_metric_value(item, f"mean_document_recall_at_{k}")
        mrr = summary_metric_value(item, f"mean_document_mrr_at_{k}")
        fact = summary_metric_value(item, f"mean_graph_fact_recall_at_{k}")
        observations = item.get("observations", item.get("runs", 0))
        errors = item.get("errors", 0)
        partial_runs = item.get("partial_runs", 0)
        lines.append(
            f"| `{strategy}` | {observations} | {errors} | "
            f"{partial_runs} | {format_metric(recall)} | {format_metric(mrr)} | "
            f"{format_metric(fact)} | {format_metric(item['median_latency_ms'])} |"
        )

    lines.extend(["", "## Парные различия к baseline", "", "| Candidate | Metric | Mean difference | 95% bootstrap CI | Observations |", "|---|---|---:|---:|---:|"])
    for candidate in candidates:
        for metric, label in (
            (f"document_recall_at_{k}", "document recall"),
            (f"document_mrr_at_{k}", "document MRR"),
            (f"graph_fact_recall_at_{k}", "graph fact recall"),
            ("latency_ms", "latency, ms"),
        ):
            pairs = paired_values(retrieval_records, baseline, candidate, metric)
            result = bootstrap_difference(pairs, bootstrap_repetitions, seed + candidates.index(candidate) * 100)
            if result is None:
                lines.append(f"| `{candidate}` | {label} | n/a | n/a | 0 |")
                continue
            mean_diff, low, high = result
            lines.append(
                f"| `{candidate}` | {label} | {mean_diff:+.3f} | [{low:+.3f}, {high:+.3f}] | {len(pairs)} |"
            )

    lines.extend(["", "## Проверка гипотезы по категориям", ""])
    categories = sorted({record["category"] for record in retrieval_records})
    for category in ("single_hop", "multi_hop"):
        if category not in categories:
            lines.append(f"- `{category}`: данных нет.")
            continue
        lines.append(f"- `{category}`:")
        category_records = [record for record in retrieval_records if record["category"] == category]
        for candidate in candidates:
            recall_metric = f"document_recall_at_{k}"
            pairs = paired_values(category_records, baseline, candidate, recall_metric)
            result = bootstrap_difference(pairs, bootstrap_repetitions, seed)
            if result is None:
                lines.append(f"  - `{candidate}` против `{baseline}`: наблюдений нет.")
            else:
                mean_diff, low, high = result
                lines.append(
                    f"  - `{candidate}` против `{baseline}`: средняя paired-разница recall {mean_diff:+.3f}, 95% CI [{low:+.3f}, {high:+.3f}], N={len(pairs)}."
                )
    if "distractor" in categories:
        lines.append("- `distractor`: приведён отдельной категорией выше в сводке по метрикам, если данные доступны.")

    lines.extend(["", "## Оценка окупаемости", ""])
    baseline_latency = metrics[baseline]["median_latency_ms"]
    for candidate in candidates:
        candidate_latency = metrics[candidate]["median_latency_ms"]
        recall_key = f"mean_document_recall_at_{k}"
        baseline_recall = summary_metric_value(metrics[baseline], recall_key)
        candidate_recall = summary_metric_value(metrics[candidate], recall_key)
        latency_change = None
        if isinstance(baseline_latency, (int, float)) and isinstance(candidate_latency, (int, float)) and baseline_latency:
            latency_change = (candidate_latency - baseline_latency) / baseline_latency
        recall_gain = None
        if isinstance(baseline_recall, (int, float)) and isinstance(candidate_recall, (int, float)):
            recall_gain = candidate_recall - baseline_recall
        qualifies = (
            recall_gain is not None
            and recall_gain >= quality_gain
            and latency_change is not None
            and latency_change <= latency_increase_limit
        )
        lines.append(
            f"- `{candidate}`: recall gain={format_metric(recall_gain)}, "
            f"latency change={('n/a' if latency_change is None else f'{latency_change:+.1%}')}; "
            f"{'критерий выполнен' if qualifies else 'критерий не выполнен или недостаточно данных'}."
        )

    if answer_summary:
        lines.extend(["", "## Сгенерированные ответы", ""])
        answer_metrics = answer_summary["metrics"]
        lines.append("| Strategy | evaluated | correctness | faithfulness | answer relevance | refusal correctness |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for strategy in answer_summary["strategies"]:
            item = answer_metrics[strategy]
            lines.append(
                f"| `{strategy}` | {item['evaluated']} | {format_metric(item['mean_correctness'])} | "
                f"{format_metric(item['mean_faithfulness'])} | {format_metric(item['mean_answer_relevance'])} | "
                f"{format_metric(item['mean_refusal_correctness'])} |"
            )
    else:
        lines.extend(["", "## Сгенерированные ответы", "", "Answer-run отсутствует: генеративные выводы не заявляются."])

    lines.extend([
        "",
        "## Ограничения",
        "",
        "- Нулевая метрика означает применимое измерение нулевого качества; `n/a` означает неприменимую или отсутствующую метрику.",
        "- Не объединяйте категории в одну среднюю оценку.",
        "- При малой выборке интервал bootstrap неустойчив и не заменяет репликацию.",
        "- Существующие артефакты должны сохраниться вне Git или в согласованном месте без персональных данных.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retrieval_summary", type=Path)
    parser.add_argument("retrieval_results", type=Path)
    parser.add_argument("--answer-summary", type=Path)
    parser.add_argument("--baseline", default="vector")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--quality-gain", type=float, default=0.05)
    parser.add_argument("--latency-increase-limit", type=float, default=0.20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.bootstrap < 100 or args.quality_gain < 0 or args.quality_gain > 1:
        parser.error("--bootstrap must be at least 100 and --quality-gain must be 0..1")
    if args.latency_increase_limit < 0:
        parser.error("--latency-increase-limit must be non-negative")
    try:
        summary = load_summary(args.retrieval_summary)
        records = load_jsonl(args.retrieval_results)
        answer = load_summary(args.answer_summary) if args.answer_summary else None
        if args.baseline not in summary.get("strategies", []):
            raise ValueError(f"baseline {args.baseline!r} is not present in retrieval summary")
        report = generate_report(
            summary,
            records,
            answer,
            args.baseline,
            args.bootstrap,
            args.seed,
            args.quality_gain,
            args.latency_increase_limit,
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Report: {args.output}")
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
