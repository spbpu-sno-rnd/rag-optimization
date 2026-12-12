"""Run labeled retrieval cases against a live retrieval-service API."""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
LEGACY_STRATEGIES = ("vector", "graph_local", "hybrid")
STRATEGIES = (*LEGACY_STRATEGIES, "graph_global")


def normalize_source(source: str) -> str:
    return PurePosixPath(source.replace("\\", "/")).as_posix().casefold()


def load_source_map(dataset: str) -> dict[str, str]:
    dataset_root = DATASETS / dataset
    corpus = dataset_root / "corpus"
    source_map = {}
    for path in corpus.rglob("*"):
        if not path.is_file() or path.name == "aliases.json":
            continue
        source = path.relative_to(corpus).as_posix()
        source_map[normalize_source(source)] = source
        source_map[normalize_source(PurePosixPath(source).with_suffix("").as_posix())] = source

    manifest_path = ROOT.parent / "ingestion-service" / "out" / "benchmark" / dataset / "manifest.json"
    if not manifest_path.is_file():
        return source_map
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != dataset or not isinstance(manifest.get("files"), list):
        raise ValueError(f"invalid prepared-corpus manifest: {manifest_path}")
    for entry in manifest["files"]:
        prepared_file = entry["prepared_file"]
        source_file = entry["source_file"]
        source_map[normalize_source(prepared_file)] = source_file
        document_id = PurePosixPath(prepared_file).with_suffix("").as_posix()
        source_map[normalize_source(document_id)] = source_file
    return source_map


def dataset_fingerprint(dataset: str) -> str:
    dataset_root = (DATASETS / dataset).resolve()
    digest = hashlib.sha256()
    for path in sorted(path for path in dataset_root.rglob("*") if path.is_file()):
        relative = path.relative_to(dataset_root).as_posix().replace("\\", "/")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def git_commit() -> dict[str, Any]:
    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=ROOT.parent,
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    dirty = run_git("status", "--porcelain")
    return {
        "head": run_git("rev-parse", "HEAD"),
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if dirty is None else bool(dirty),
    }


def document_and_chunk_counts(dataset: str) -> dict[str, int | None]:
    dataset_root = DATASETS / dataset
    documents = sum(
        1 for path in (dataset_root / "corpus").rglob("*")
        if path.is_file() and path.name != "aliases.json"
    )
    chunk_paths = [
        ROOT.parent / "ingestion-service" / "out" / "benchmark" / dataset / "chunks.jsonl",
        ROOT.parent / "ingestion-service" / "out" / f"{dataset}-chunks.jsonl",
        ROOT.parent / "ingestion-service" / "out" / "benchmark-medical-chunks.jsonl",
    ]
    chunk_count = None
    for chunk_path in chunk_paths:
        if chunk_path.is_file():
            with chunk_path.open(encoding="utf-8") as stream:
                chunk_count = sum(1 for line in stream if line.strip())
            break
    return {"documents": documents, "chunks": chunk_count}


def get_optional_json(url: str, timeout: float) -> dict[str, Any] | None:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.load(response)
        return value if isinstance(value, dict) else None
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, TimeoutError):
        return None


def environment_metadata() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "docker_available": shutil.which("docker") is not None,
    }


def tool_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("docker", "go", "ollama"):
        executable = shutil.which(name)
        if executable is None:
            continue
        try:
            result = subprocess.run(
                [name, "--version"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            versions[name] = (result.stdout or result.stderr).strip()
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            versions[name] = None
    return versions


def result_source(result: dict[str, Any], source_map: dict[str, str]) -> str:
    metadata = result.get("metadata") or {}
    source = metadata.get("source", "")
    if source:
        normalized = normalize_source(source)
        if normalized in source_map:
            return source_map[normalized]
    document_id = result.get("document_id", "")
    if document_id:
        normalized = normalize_source(document_id)
        if normalized in source_map:
            return source_map[normalized]
    return source


def metric_name(name: str, k: int) -> str:
    return f"{name}_at_{k}"


def score_response(
    case: dict[str, Any],
    response: dict[str, Any],
    source_map: dict[str, str],
    strategy: str,
    k: int,
) -> dict[str, Any]:
    results = response.get("results")
    graph_facts = response.get("graph_facts")
    if not isinstance(results, list) or not isinstance(graph_facts, list):
        raise ValueError("search response must contain results and graph_facts arrays")

    gold_sources = {normalize_source(source) for source in case["gold_evidence"]}
    result_sources = [result_source(result, source_map) for result in results]
    normalized_result_sources = [
        normalize_source(source) if source else None for source in result_sources
    ]
    retrieved_documents = list(dict.fromkeys(
        source for source in normalized_result_sources if source is not None
    ))
    applicable_evidence = bool(case["answerable"] and gold_sources)
    if applicable_evidence:
        chunk_precision = (
            sum(source in gold_sources for source in normalized_result_sources if source is not None)
            / k
        )
        top_documents = retrieved_documents[:k]
        document_precision = sum(source in gold_sources for source in top_documents) / k
        document_recall = len(gold_sources.intersection(top_documents)) / len(gold_sources)
        document_hit = float(any(source in gold_sources for source in top_documents))
        first_relevant_rank = next(
            (rank for rank, source in enumerate(top_documents, start=1) if source in gold_sources),
            None,
        )
        document_mrr = 1 / first_relevant_rank if first_relevant_rank is not None else 0.0
    else:
        chunk_precision = None
        document_precision = None
        document_recall = None
        document_hit = None
        document_mrr = None

    fact_precision = None
    fact_recall = None
    required_facts = case["required_facts"]
    if strategy != "vector" and required_facts:
        result_sources_by_id = {
            result.get("id"): normalize_source(source)
            for result, source in zip(results[:k], result_sources)
            if result.get("id") and source
        }
        expected_facts = {
            (
                expected["source_entity"].casefold(),
                expected["relation_type"].casefold(),
                expected["target_entity"].casefold(),
                normalize_source(expected["evidence_source"]),
            )
            for expected in required_facts
        }
        retrieved_facts = set()
        for actual in graph_facts:
            triple = (
                str(actual.get("source_entity", "")).casefold(),
                str(actual.get("relation_type", "")).casefold(),
                str(actual.get("target_entity", "")).casefold(),
            )
            source_chunk_ids = actual.get("source_chunk_ids", [])
            fact_sources = {
                result_sources_by_id[chunk_id]
                for chunk_id in source_chunk_ids
                if chunk_id in result_sources_by_id
            }
            if not fact_sources:
                fact_sources = {None}
            retrieved_facts.update((*triple, source) for source in fact_sources)
        fact_precision = (
            len(expected_facts.intersection(retrieved_facts)) / len(retrieved_facts)
            if retrieved_facts
            else None
        )
        fact_recall = len(expected_facts.intersection(retrieved_facts)) / len(expected_facts)

    scores = {
        "metric_k": k,
        "retrieved_sources": [result_source(result, source_map) for result in results],
        "result_count": len(results),
        "partial": bool(response.get("partial", False)),
        "vector_status": response.get("vector_status"),
        "graph_status": response.get("graph_status"),
    }
    scores[metric_name("chunk_precision", k)] = chunk_precision
    scores[metric_name("document_precision", k)] = document_precision
    scores[metric_name("document_recall", k)] = document_recall
    scores[metric_name("document_hit", k)] = document_hit
    scores[metric_name("document_mrr", k)] = document_mrr
    scores[metric_name("graph_fact_precision", k)] = fact_precision
    scores[metric_name("graph_fact_recall", k)] = fact_recall
    return scores


def post_search(base_url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"retrieval returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"could not reach retrieval service: {error.reason}") from error
    if not isinstance(value, dict):
        raise RuntimeError("retrieval response must be a JSON object")
    return value


def get_supported_strategies(base_url: str, timeout: float) -> tuple[str, ...]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/capabilities",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace").strip()
        error.close()
        if error.code == 404:
            print(
                "Retrieval API does not expose /v1/capabilities; "
                "graph_global is disabled and legacy strategies will be used."
            )
            return LEGACY_STRATEGIES
        raise RuntimeError(
            f"could not read retrieval capabilities (HTTP {error.code}): {detail}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"could not reach retrieval service: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("retrieval capabilities must be valid JSON") from error

    advertised = value.get("strategies") if isinstance(value, dict) else None
    if (
        not isinstance(advertised, list)
        or not all(isinstance(item, str) and item for item in advertised)
        or len(advertised) != len(set(advertised))
    ):
        raise RuntimeError(
            "retrieval capabilities must contain a unique strategies array of strings"
        )
    supported = set(advertised)
    strategies = tuple(strategy for strategy in STRATEGIES if strategy in supported)
    if not strategies:
        raise RuntimeError("retrieval API advertises no supported benchmark strategies")
    return strategies


def ingestion_query_cache_status(capabilities: dict[str, Any] | None, timeout: float) -> dict[str, Any] | None:
    """Report whether ingestion served warm query preprocessing during the run."""
    config = capabilities.get("config") if isinstance(capabilities, dict) else None
    ingestion_url = config.get("ingestion_url") if isinstance(config, dict) else None
    if not isinstance(ingestion_url, str) or not ingestion_url.strip():
        return None
    health = get_optional_json(ingestion_url.strip().rstrip("/") + "/healthz", timeout)
    if not isinstance(health, dict):
        return None
    cache = health.get("query_cache")
    return cache if isinstance(cache, dict) else None


def percentile95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def summarize(
    records: list[dict[str, Any]],
    strategies: tuple[str, ...] = STRATEGIES,
    k: int = 10,
) -> dict[str, Any]:
    summary = {}
    for strategy in strategies:
        strategy_records = [
            record for record in records
            if record["strategy"] == strategy
        ]
        successful = [record for record in strategy_records if "error" not in record]
        category_names = sorted({record["category"] for record in strategy_records})
        summary[strategy] = summarize_records(strategy_records, successful, k)
        summary[strategy]["by_category"] = {
            category: summarize_records(
                [record for record in strategy_records if record["category"] == category],
                [record for record in successful if record["category"] == category],
                k,
            )
            for category in category_names
        }
    return summary


def summarize_records(
    records: list[dict[str, Any]],
    successful: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    latencies = [record["latency_ms"] for record in successful]
    summary = {
        "observations": len(records),
        "runs": len(successful),
        "errors": len(records) - len(successful),
        "partial_runs": sum(record["partial"] for record in successful),
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": percentile95(latencies),
        "metric_k": k,
    }
    for metric in (
        "chunk_precision",
        "document_precision",
        "document_recall",
        "document_hit",
        "document_mrr",
        "graph_fact_precision",
        "graph_fact_recall",
    ):
        name = metric_name(metric, k)
        summary[f"mean_{name}"] = mean_metric(successful, name)
    return summary


def mean_metric(records: list[dict[str, Any]], field: str) -> float | None:
    values = [record[field] for record in records if record[field] is not None]
    return statistics.mean(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="dataset directory under benchmark/datasets")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="test")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--graph-depth", type=int, choices=(1, 2), default=2)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0, help="number of warm-up calls per strategy")
    parser.add_argument(
        "--strategy-order",
        default=None,
        help="comma-separated strategy order, e.g. vector,graph_local,hybrid",
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help=(
            "comma-separated subset of advertised strategies to benchmark, "
            "e.g. vector,hybrid; a subset makes runs comparable only within itself"
        ),
    )
    parser.add_argument(
        "--case-limit",
        type=int,
        default=None,
        help="benchmark only the first N cases of the split (fast iteration)",
    )
    parser.add_argument(
        "--case-ids",
        default=None,
        help="comma-separated case ids to benchmark, e.g. S01,M02 (fast iteration)",
    )
    parser.add_argument(
        "--indexing-duration-ms",
        type=float,
        default=None,
        help="measured full index rebuild duration; omit if not measured",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.limit < 1 or args.repeat < 1 or args.warmup < 0 or args.timeout <= 0:
        parser.error("--limit, --repeat, and --timeout must be positive; --warmup must not be negative")
    if args.indexing_duration_ms is not None and args.indexing_duration_ms < 0:
        parser.error("--indexing-duration-ms must not be negative")
    dataset = (DATASETS / args.dataset).resolve()
    if dataset.parent != DATASETS.resolve() or not dataset.is_dir():
        parser.error(f"unknown dataset {args.dataset!r}")
    query_path = dataset / "queries.jsonl"
    if not query_path.is_file():
        parser.error(f"dataset has no queries.jsonl: {query_path}")
    cases = [
        json.loads(line)
        for line in query_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.split != "all":
        cases = [case for case in cases if case["split"] == args.split]
    if not cases:
        parser.error(f"no cases found for split {args.split!r}")
    available_case_count = len(cases)

    requested_case_ids: tuple[str, ...] | None = None
    if args.case_ids:
        if args.case_limit is not None:
            parser.error("--case-ids and --case-limit are mutually exclusive")
        requested_case_ids = tuple(
            item.strip() for item in args.case_ids.split(",") if item.strip()
        )
        if not requested_case_ids:
            parser.error("--case-ids must list at least one case id")
        known_ids = {case["id"] for case in cases}
        unknown_ids = [case_id for case_id in requested_case_ids if case_id not in known_ids]
        if unknown_ids:
            parser.error(
                f"--case-ids contains cases outside split {args.split!r}: {unknown_ids}"
            )
        by_id = {case["id"]: case for case in cases}
        cases = [by_id[case_id] for case_id in dict.fromkeys(requested_case_ids)]
    elif args.case_limit is not None:
        if args.case_limit < 1:
            parser.error("--case-limit must be positive")
        cases = cases[:args.case_limit]

    try:
        strategies = get_supported_strategies(args.url, args.timeout)
    except RuntimeError as error:
        parser.error(str(error))
    advertised_strategies = strategies

    if args.strategy_order and args.strategies:
        parser.error("--strategy-order and --strategies are mutually exclusive")

    if args.strategy_order:
        requested = tuple(item.strip() for item in args.strategy_order.split(",") if item.strip())
        if len(requested) != len(set(requested)):
            parser.error("--strategy-order must not contain duplicates")
        unknown = set(requested) - set(strategies)
        if unknown:
            parser.error(
                f"--strategy-order contains unsupported strategies: {sorted(unknown)}"
            )
        missing = set(strategies) - set(requested)
        if missing:
            parser.error(
                f"--strategy-order must include every advertised strategy: {sorted(missing)}"
            )
        strategies = requested
    elif args.strategies:
        requested = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
        if not requested:
            parser.error("--strategies must list at least one strategy")
        if len(requested) != len(set(requested)):
            parser.error("--strategies must not contain duplicates")
        unknown = set(requested) - set(strategies)
        if unknown:
            parser.error(f"--strategies contains unsupported strategies: {sorted(unknown)}")
        strategies = requested

    source_map = load_source_map(args.dataset)
    records = []
    call_sequence = 0

    if args.warmup:
        warmup_case = cases[0]
        for strategy in strategies:
            for warmup_iteration in range(1, args.warmup + 1):
                payload = {
                    "query": warmup_case["query"],
                    "strategy": strategy,
                    "limit": args.limit,
                }
                if strategy != "graph_global":
                    payload["graph_depth"] = args.graph_depth
                call_sequence += 1
                try:
                    post_search(args.url, payload, args.timeout)
                    warmup_error = ""
                except RuntimeError as error:
                    warmup_error = str(error)
                print(
                    f"WARMUP {strategy} run={warmup_iteration} "
                    f"sequence={call_sequence} error={warmup_error}"
                )

    for case in cases:
        for strategy in strategies:
            for iteration in range(1, args.repeat + 1):
                call_sequence += 1
                payload = {
                    "query": case["query"],
                    "strategy": strategy,
                    "limit": args.limit,
                }
                if strategy != "graph_global":
                    payload["graph_depth"] = args.graph_depth
                started = time.perf_counter()
                record = {
                    "case_id": case["id"],
                    "split": case["split"],
                    "category": case["category"],
                    "strategy": strategy,
                    "iteration": iteration,
                    "metric_k": args.limit,
                    "call_sequence": call_sequence,
                    "warmup_calls": args.warmup,
                    "partial": None,
                    "vector_status": None,
                    "graph_status": None,
                }
                try:
                    response = post_search(args.url, payload, args.timeout)
                    record.update(score_response(case, response, source_map, strategy, args.limit))
                except RuntimeError as error:
                    record["error"] = str(error)
                record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
                records.append(record)
                print(
                    f"{case['id']} {strategy} run={iteration} "
                    f"latency_ms={record['latency_ms']} "
                    f"error={record.get('error', '')}"
                )

    created_at = datetime.now(timezone.utc)
    timestamp = created_at.strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or (
        ROOT.parent / "ingestion-service" / "out" / "benchmark-results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}-{args.split}-{timestamp}"
    results_path = output_dir / f"{stem}.jsonl"
    summary_path = output_dir / f"{stem}.summary.json"
    if results_path.exists() or summary_path.exists():
        raise FileExistsError(f"benchmark output already exists for timestamp {timestamp}")

    counts = document_and_chunk_counts(args.dataset)
    capabilities = get_optional_json(args.url.rstrip("/") + "/v1/capabilities", args.timeout)
    ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_version = get_optional_json(ollama_url.rstrip("/") + "/api/version", args.timeout)
    ollama_tags = get_optional_json(ollama_url.rstrip("/") + "/api/tags", args.timeout)
    models: dict[str, Any] = {
        "embedding": {
            "name": "intfloat/multilingual-e5-small",
            "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
            "dimension": 384,
        },
        "generation": {
            "configured_model": os.environ.get("GENERATION_MODEL"),
            "ollama_version": ollama_version,
        },
    }
    if isinstance(ollama_tags, dict):
        models["ollama_models"] = ollama_tags.get("models")

    query_cache = ingestion_query_cache_status(capabilities, args.timeout)
    summary = {
        "schema_version": 2,
        "created_at": created_at.isoformat(),
        "dataset": args.dataset,
        "dataset_fingerprint": dataset_fingerprint(args.dataset),
        "split": args.split,
        "query_count": len(cases),
        "strategies": list(strategies),
        "limit": args.limit,
        "graph_depth": args.graph_depth,
        "repeat": args.repeat,
        "warmup": {
            "calls_per_strategy": args.warmup,
            "warmup_query_case_id": cases[0]["id"],
            "excluded_from_retrieval_metrics": True,
        },
        "case_selection": {
            "split": args.split,
            "case_limit": args.case_limit,
            "requested_case_ids": list(requested_case_ids) if requested_case_ids else None,
            "selected_case_ids": [case["id"] for case in cases],
            "is_full_split": len(cases) == available_case_count,
        },
        "strategy_selection": {
            "advertised": list(advertised_strategies),
            "benchmarked": list(strategies),
            "is_subset": set(strategies) != set(advertised_strategies),
        },
        "query_cache": {
            "status": query_cache,
            "affects_retrieval_latency": True,
            "note": (
                "enabled: retrieval latency excludes repeated query preprocessing; "
                "disabled or unknown: every call pays cold query preprocessing"
            ),
        },
        "execution_order": {
            "strategies": list(strategies),
            "cases": "dataset order",
            "sequence": "warmup first, then case-major/strategy-major/repeat",
        },
        "search_parameters": {
            "limit": args.limit,
            "graph_depth": args.graph_depth,
            "repeat": args.repeat,
            "timeout_seconds": args.timeout,
        },
        "commit": git_commit(),
        "document_count": counts["documents"],
        "chunk_count": counts["chunks"],
        "models": models,
        "service_versions": {
            "retrieval": capabilities.get("service") if capabilities else None,
            "retrieval_config": capabilities.get("config") if capabilities else None,
            "tool_versions": tool_versions(),
        },
        "environment": environment_metadata(),
        "indexing": {
            "duration_ms": args.indexing_duration_ms,
            "measured": args.indexing_duration_ms is not None,
            "cost_is_reported_separately": True,
            "retrieval_cost_is_reported_separately": True,
        },
        "resource_measurement": {
            "method": "CLI-supplied wall-clock indexing duration; retrieval latency is measured locally per HTTP call",
            "cpu_memory_usage": None,
            "gpu_usage": None,
            "platform_limits": "CPU, memory, GPU and background process usage are not claimed unless measured",
        },
        "metrics": summarize(records, strategies, args.limit),
    }
    results_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")
    print(json.dumps(summary["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
