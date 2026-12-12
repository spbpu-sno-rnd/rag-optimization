import io
import json
import tempfile
import urllib.error
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmark.src import run_retrieval
from benchmark.src.run_retrieval import (
    LEGACY_STRATEGIES,
    STRATEGIES,
    get_supported_strategies,
    percentile95,
    score_response,
    summarize,
)


class RetrievalScoringTests(unittest.TestCase):
    def test_legacy_strategies_run_all_medical_test_cases(self):
        with tempfile.TemporaryDirectory() as output_directory:
            response = {
                "results": [],
                "graph_facts": [],
                "partial": False,
                "vector_status": "ok",
                "graph_status": "ok",
            }
            with (
                patch(
                    "sys.argv",
                    [
                        "run_retrieval.py",
                        "03_medical_records",
                        "--split",
                        "test",
                        "--output-dir",
                        output_directory,
                    ],
                ),
                patch("benchmark.src.run_retrieval.post_search", return_value=response) as post_search,
                patch(
                    "benchmark.src.run_retrieval.get_supported_strategies",
                    return_value=LEGACY_STRATEGIES,
                ),
                redirect_stdout(io.StringIO()),
            ):
                result = run_retrieval.main()

            self.assertEqual(result, 0)
            self.assertEqual(post_search.call_count, 15)
            summary_path = next(Path(output_directory).glob("*.summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["query_count"], 5)
            self.assertEqual(summary["strategies"], list(LEGACY_STRATEGIES))
            self.assertEqual(summary["metrics"]["vector"]["metric_k"], 10)
            self.assertIn("mean_document_precision_at_10",
                          summary["metrics"]["vector"])
            results_path = next(Path(output_directory).glob("*.jsonl"))
            first_record = json.loads(results_path.read_text(
                encoding="utf-8").splitlines()[0])
            self.assertEqual(first_record["metric_k"], 10)
            self.assertIn("document_precision_at_10", first_record)

    def test_graph_global_runs_only_when_advertised_and_omits_graph_depth(self):
        with tempfile.TemporaryDirectory() as output_directory:
            response = {
                "results": [],
                "graph_facts": [],
                "partial": False,
                "vector_status": "ok",
                "graph_status": "ok",
            }
            with (
                patch(
                    "sys.argv",
                    [
                        "run_retrieval.py",
                        "01_pilot_acme",
                        "--split",
                        "test",
                        "--output-dir",
                        output_directory,
                    ],
                ),
                patch(
                    "benchmark.src.run_retrieval.post_search",
                    return_value=response,
                ) as post_search,
                patch(
                    "benchmark.src.run_retrieval.get_supported_strategies",
                    return_value=STRATEGIES,
                ),
                redirect_stdout(io.StringIO()),
            ):
                result = run_retrieval.main()

            self.assertEqual(result, 0)
            self.assertEqual(post_search.call_count, 84)
            global_payloads = [
                call.args[1]
                for call in post_search.call_args_list
                if call.args[1]["strategy"] == "graph_global"
            ]
            self.assertEqual(len(global_payloads), 21)
            self.assertTrue(
                all("graph_depth" not in payload for payload in global_payloads))
            summary_path = next(Path(output_directory).glob("*.summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["query_count"], 21)
            self.assertEqual(summary["strategies"], list(STRATEGIES))
            self.assertNotIn("strategy_source", summary)
            self.assertEqual(
                summary["metrics"]["graph_global"]["by_category"]["global"]["runs"],
                1,
            )

    def test_legacy_api_without_capabilities_disables_graph_global(self):
        error = urllib.error.HTTPError(
            "http://retrieval/v1/capabilities",
            404,
            "not found",
            {},
            io.BytesIO(b'{"error":"not found"}'),
        )
        with (
            patch("benchmark.src.run_retrieval.urllib.request.urlopen",
                  side_effect=error),
            redirect_stdout(io.StringIO()),
        ):
            strategies = get_supported_strategies("http://retrieval", 1.0)

        self.assertEqual(strategies, LEGACY_STRATEGIES)

    def test_capabilities_choose_only_advertised_benchmark_strategies(self):
        response = io.BytesIO(json.dumps({
            "strategies": ["vector", "graph_local", "hybrid"],
        }).encode("utf-8"))
        with patch("benchmark.src.run_retrieval.urllib.request.urlopen", return_value=response):
            strategies = get_supported_strategies("http://retrieval", 1.0)

        self.assertEqual(strategies, LEGACY_STRATEGIES)

    def test_capabilities_enable_graph_global_when_advertised(self):
        response = io.BytesIO(json.dumps({
            "strategies": ["vector", "graph_local", "graph_global", "hybrid"],
        }).encode("utf-8"))
        with patch("benchmark.src.run_retrieval.urllib.request.urlopen", return_value=response):
            strategies = get_supported_strategies("http://retrieval", 1.0)

        self.assertEqual(strategies, STRATEGIES)

    def test_scores_evidence_and_fact_coverage_after_source_mapping(self):
        case = {
            "answerable": True,
            "gold_evidence": ["contract.pdf"],
            "required_facts": [{
                "source_entity": "A",
                "relation_type": "signed",
                "target_entity": "B",
                "evidence_source": "contract.pdf",
            }],
        }
        response = {
            "results": [
                {"id": "chunk-1", "metadata": {"source": "contract.pdf.md"}},
                {"id": "chunk-2", "metadata": {"source": "irrelevant.md"}},
            ],
            "graph_facts": [{
                "source_entity": "A",
                "relation_type": "signed",
                "target_entity": "B",
                "source_chunk_ids": ["chunk-1"],
            }],
            "partial": False,
            "vector_status": "ok",
            "graph_status": "ok",
        }

        got = score_response(
            case,
            response,
            {"contract.pdf.md": "contract.pdf"},
            "hybrid",
            2,
        )

        self.assertEqual(got["chunk_precision_at_2"], 0.5)
        self.assertEqual(got["document_precision_at_2"], 0.5)
        self.assertEqual(got["document_recall_at_2"], 1.0)
        self.assertEqual(got["document_hit_at_2"], 1.0)
        self.assertEqual(got["document_mrr_at_2"], 1.0)
        self.assertEqual(got["graph_fact_precision_at_2"], 1.0)
        self.assertEqual(got["graph_fact_recall_at_2"], 1.0)

    def test_vector_does_not_claim_graph_fact_recall(self):
        case = {
            "answerable": True,
            "gold_evidence": ["source.md"],
            "required_facts": [{
                "source_entity": "A",
                "relation_type": "related_to",
                "target_entity": "B",
                "evidence_source": "source.md",
            }],
        }
        response = {
            "results": [{"id": "chunk-1", "metadata": {"source": "source.md"}}],
            "graph_facts": [],
        }

        got = score_response(case, response, {}, "vector", 10)

        self.assertIsNone(got["graph_fact_recall_at_10"])
        self.assertIsNone(got["graph_fact_precision_at_10"])
        self.assertEqual(got["document_recall_at_10"], 1.0)

    def test_graph_global_scores_evidence_and_fact_coverage(self):
        case = {
            "answerable": True,
            "gold_evidence": ["source-a.md", "source-b.md"],
            "required_facts": [{
                "source_entity": "Acme",
                "relation_type": "partnered_with",
                "target_entity": "Northstar",
                "evidence_source": "source-a.md",
            }],
        }
        response = {
            "results": [
                {"id": "chunk-a", "metadata": {"source": "source-a.md"}},
                {"id": "chunk-b", "metadata": {"source": "source-b.md"}},
            ],
            "graph_facts": [{
                "source_entity": "Acme",
                "relation_type": "partnered_with",
                "target_entity": "Northstar",
                "community_id": "community-1",
                "source_chunk_ids": ["chunk-a"],
            }],
        }

        got = score_response(case, response, {}, "graph_global", 2)

        self.assertEqual(got["document_recall_at_2"], 1.0)
        self.assertEqual(got["graph_fact_recall_at_2"], 1.0)

    def test_graph_results_map_document_id_when_metadata_is_absent(self):
        case = {
            "answerable": True,
            "gold_evidence": ["contract.pdf"],
            "required_facts": [{
                "source_entity": "A",
                "relation_type": "signed",
                "target_entity": "B",
                "evidence_source": "contract.pdf",
            }],
        }
        response = {
            "results": [{"id": "chunk-1", "document_id": "contract.pdf"}],
            "graph_facts": [{
                "source_entity": "A",
                "relation_type": "signed",
                "target_entity": "B",
                "source_chunk_ids": ["chunk-1"],
            }],
        }

        got = score_response(
            case,
            response,
            {"contract.pdf": "contract.pdf"},
            "graph_local",
            10,
        )

        self.assertEqual(got["document_recall_at_10"], 1.0)
        self.assertEqual(got["graph_fact_precision_at_10"], 1.0)
        self.assertEqual(got["graph_fact_recall_at_10"], 1.0)

    def test_document_metrics_deduplicate_chunks_and_use_ranked_unique_documents(self):
        case = {
            "answerable": True,
            "gold_evidence": ["first.md", "third.md"],
            "required_facts": [],
        }
        response = {
            "results": [
                {"id": "first-1", "metadata": {"source": "first.md"}},
                {"id": "first-2", "metadata": {"source": "first.md"}},
                {"id": "third-1", "metadata": {"source": "third.md"}},
                {"id": "other-1", "metadata": {"source": "other.md"}},
            ],
            "graph_facts": [],
        }

        got = score_response(case, response, {}, "vector", 3)

        self.assertEqual(got["chunk_precision_at_3"], 1.0)
        self.assertEqual(got["document_precision_at_3"], 2 / 3)
        self.assertEqual(got["document_recall_at_3"], 1.0)
        self.assertEqual(got["document_hit_at_3"], 1.0)
        self.assertEqual(got["document_mrr_at_3"], 1.0)

    def test_document_ranking_metrics_reflect_order(self):
        case = {
            "answerable": True,
            "gold_evidence": ["gold-a.md", "gold-b.md"],
            "required_facts": [],
        }
        response = {
            "results": [
                {"metadata": {"source": "other.md"}},
                {"metadata": {"source": "gold-b.md"}},
                {"metadata": {"source": "gold-a.md"}},
            ],
            "graph_facts": [],
        }

        got = score_response(case, response, {}, "vector", 3)

        self.assertEqual(got["document_precision_at_3"], 2 / 3)
        self.assertEqual(got["document_recall_at_3"], 1.0)
        self.assertEqual(got["document_hit_at_3"], 1.0)
        self.assertEqual(got["document_mrr_at_3"], 0.5)

    def test_empty_results_score_zero_but_unanswerable_metrics_are_null(self):
        response = {"results": [], "graph_facts": []}
        answerable = {
            "answerable": True,
            "gold_evidence": ["source.md"],
            "required_facts": [{
                "source_entity": "A",
                "relation_type": "related_to",
                "target_entity": "B",
                "evidence_source": "source.md",
            }],
        }

        empty_scores = score_response(
            answerable, response, {}, "graph_local", 5)
        self.assertEqual(empty_scores["chunk_precision_at_5"], 0.0)
        self.assertEqual(empty_scores["document_precision_at_5"], 0.0)
        self.assertEqual(empty_scores["document_recall_at_5"], 0.0)
        self.assertEqual(empty_scores["document_hit_at_5"], 0.0)
        self.assertEqual(empty_scores["document_mrr_at_5"], 0.0)
        self.assertIsNone(empty_scores["graph_fact_precision_at_5"])
        self.assertEqual(empty_scores["graph_fact_recall_at_5"], 0.0)

        without_fact_labels = {
            "answerable": True,
            "gold_evidence": ["source.md"],
            "required_facts": [],
        }
        unlabeled_scores = score_response(
            without_fact_labels,
            response,
            {},
            "graph_local",
            5,
        )
        self.assertEqual(unlabeled_scores["document_recall_at_5"], 0.0)
        self.assertIsNone(unlabeled_scores["graph_fact_precision_at_5"])
        self.assertIsNone(unlabeled_scores["graph_fact_recall_at_5"])

        unanswerable = {
            "answerable": False,
            "gold_evidence": [],
            "required_facts": [],
        }
        unanswerable_scores = score_response(
            unanswerable, response, {}, "hybrid", 5)
        for metric in (
            "chunk_precision_at_5",
            "document_precision_at_5",
            "document_recall_at_5",
            "document_hit_at_5",
            "document_mrr_at_5",
            "graph_fact_precision_at_5",
            "graph_fact_recall_at_5",
        ):
            self.assertIsNone(unanswerable_scores[metric])

    def test_fact_metrics_require_matching_direction_and_evidence_source(self):
        case = {
            "answerable": True,
            "gold_evidence": ["expected.md"],
            "required_facts": [{
                "source_entity": "A",
                "relation_type": "related_to",
                "target_entity": "B",
                "evidence_source": "expected.md",
            }],
        }
        response = {
            "results": [
                {"id": "expected", "metadata": {"source": "expected.md"}},
                {"id": "wrong", "metadata": {"source": "wrong.md"}},
            ],
            "graph_facts": [
                {
                    "source_entity": "B",
                    "relation_type": "related_to",
                    "target_entity": "A",
                    "source_chunk_ids": ["expected"],
                },
                {
                    "source_entity": "A",
                    "relation_type": "related_to",
                    "target_entity": "B",
                    "source_chunk_ids": ["wrong"],
                },
                {
                    "source_entity": "A",
                    "relation_type": "related_to",
                    "target_entity": "B",
                    "source_chunk_ids": ["expected"],
                },
            ],
        }

        got = score_response(case, response, {}, "graph_local", 2)

        self.assertEqual(got["graph_fact_precision_at_2"], 1 / 3)
        self.assertEqual(got["graph_fact_recall_at_2"], 1.0)

    def test_percentile95_uses_nearest_rank(self):
        self.assertEqual(percentile95([1, 2, 3, 4, 5]), 5)
        self.assertIsNone(percentile95([]))

    def test_warmup_and_strategy_order_are_explicit_and_excluded_from_records(self):
        with tempfile.TemporaryDirectory() as output_directory:
            response = {"results": [], "graph_facts": []}
            with (
                patch(
                    "sys.argv",
                    [
                        "run_retrieval.py",
                        "03_medical_records",
                        "--split",
                        "test",
                        "--repeat",
                        "1",
                        "--warmup",
                        "2",
                        "--strategy-order",
                        "hybrid,vector,graph_local",
                        "--output-dir",
                        output_directory,
                    ],
                ),
                patch("benchmark.src.run_retrieval.post_search", return_value=response) as post_search,
                patch(
                    "benchmark.src.run_retrieval.get_supported_strategies",
                    return_value=LEGACY_STRATEGIES,
                ),
                redirect_stdout(io.StringIO()),
            ):
                result = run_retrieval.main()

            self.assertEqual(result, 0)
            self.assertEqual(post_search.call_count, 6 + 15)
            summary_path = next(Path(output_directory).glob("*.summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                summary["execution_order"]["strategies"],
                ["hybrid", "vector", "graph_local"],
            )
            self.assertEqual(summary["warmup"]["calls_per_strategy"], 2)
            self.assertEqual(summary["warmup"]
                             ["excluded_from_retrieval_metrics"], True)

    def test_strategy_subset_benchmarks_only_requested_strategies(self):
        with tempfile.TemporaryDirectory() as output_directory:
            response = {"results": [], "graph_facts": []}
            with (
                patch(
                    "sys.argv",
                    [
                        "run_retrieval.py",
                        "01_pilot_acme",
                        "--split",
                        "test",
                        "--repeat",
                        "1",
                        "--warmup",
                        "1",
                        "--strategies",
                        "vector,hybrid",
                        "--case-limit",
                        "3",
                        "--output-dir",
                        output_directory,
                    ],
                ),
                patch("benchmark.src.run_retrieval.post_search", return_value=response) as post_search,
                patch(
                    "benchmark.src.run_retrieval.get_supported_strategies",
                    return_value=STRATEGIES,
                ),
                redirect_stdout(io.StringIO()),
            ):
                result = run_retrieval.main()

            self.assertEqual(result, 0)
            # 2 warm-up calls (one per selected strategy) + 3 cases * 2 strategies.
            self.assertEqual(post_search.call_count, 2 + 6)
            summary = json.loads(
                next(Path(output_directory).glob("*.summary.json")).read_text(
                    encoding="utf-8")
            )
            self.assertEqual(summary["strategies"], ["vector", "hybrid"])
            self.assertEqual(summary["strategy_selection"]["benchmarked"], ["vector", "hybrid"])
            self.assertEqual(
                summary["strategy_selection"]["advertised"], list(STRATEGIES)
            )
            self.assertTrue(summary["strategy_selection"]["is_subset"])

    def test_case_limit_and_case_ids_select_a_smoke_subset(self):
        with tempfile.TemporaryDirectory() as output_directory:
            response = {"results": [], "graph_facts": []}
            common = [
                patch("benchmark.src.run_retrieval.post_search", return_value=response),
                patch(
                    "benchmark.src.run_retrieval.get_supported_strategies",
                    return_value=STRATEGIES,
                ),
                redirect_stdout(io.StringIO()),
            ]
            with patch(
                "sys.argv",
                [
                    "run_retrieval.py",
                    "01_pilot_acme",
                    "--split",
                    "test",
                    "--repeat",
                    "1",
                    "--strategies",
                    "vector",
                    "--case-limit",
                    "2",
                    "--output-dir",
                    output_directory,
                ],
            ), common[0], common[1], common[2]:
                self.assertEqual(run_retrieval.main(), 0)

            summary = json.loads(
                next(Path(output_directory).glob("*.summary.json")).read_text(
                    encoding="utf-8")
            )
            self.assertEqual(len(summary["case_selection"]["selected_case_ids"]), 2)
            self.assertEqual(summary["case_selection"]["case_limit"], 2)
            self.assertFalse(summary["case_selection"]["is_full_split"])

    def test_case_ids_reject_cases_outside_the_split(self):
        with tempfile.TemporaryDirectory() as output_directory:
            with (
                patch(
                    "sys.argv",
                    [
                        "run_retrieval.py",
                        "01_pilot_acme",
                        "--split",
                        "test",
                        "--case-ids",
                        "S01",
                        "--output-dir",
                        output_directory,
                    ],
                ),
                patch(
                    "benchmark.src.run_retrieval.get_supported_strategies",
                    return_value=STRATEGIES,
                ),
                redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                run_retrieval.main()

    def test_query_cache_status_comes_from_ingestion_health(self):
        capabilities = {"config": {"ingestion_url": "http://ingestion.local:8081"}}
        health = {
            "status": "ok",
            "query_cache": {"enabled": True, "entries": 512, "ttl_seconds": 900, "size": 3},
        }
        with patch(
            "benchmark.src.run_retrieval.get_optional_json", return_value=health
        ) as get_json:
            got = run_retrieval.ingestion_query_cache_status(capabilities, 5)

        self.assertTrue(got["enabled"])
        self.assertEqual(got["entries"], 512)
        self.assertEqual(
            get_json.call_args[0][0], "http://ingestion.local:8081/healthz"
        )

    def test_query_cache_status_is_absent_without_reported_ingestion_url(self):
        self.assertIsNone(run_retrieval.ingestion_query_cache_status({"config": {}}, 5))
        self.assertIsNone(run_retrieval.ingestion_query_cache_status(None, 5))

    def test_summary_excludes_failed_requests_from_latency_metrics(self):
        records = [
            {"strategy": "vector", "category": "single_hop", "latency_ms": 100, "partial": False,
             "chunk_precision_at_10": 1.0, "document_precision_at_10": 1.0,
             "document_recall_at_10": 1.0, "document_hit_at_10": 1.0,
             "document_mrr_at_10": 1.0, "graph_fact_precision_at_10": None,
             "graph_fact_recall_at_10": None},
            {"strategy": "vector", "category": "single_hop", "error": "unavailable"},
        ]

        got = summarize(records)

        self.assertEqual(got["vector"]["runs"], 1)
        self.assertEqual(got["vector"]["errors"], 1)
        self.assertEqual(got["vector"]["median_latency_ms"], 100)
        self.assertEqual(got["vector"]["mean_chunk_precision_at_10"], 1.0)
        self.assertEqual(got["vector"]["metric_k"], 10)
        self.assertEqual(got["vector"]["by_category"]["single_hop"]["runs"], 1)


if __name__ == "__main__":
    unittest.main()
