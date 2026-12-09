import io
import json
import tempfile
import urllib.error
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmark import run_retrieval
from benchmark.run_retrieval import (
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
                patch("benchmark.run_retrieval.post_search", return_value=response) as post_search,
                patch(
                    "benchmark.run_retrieval.get_supported_strategies",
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
                    "benchmark.run_retrieval.post_search",
                    return_value=response,
                ) as post_search,
                patch(
                    "benchmark.run_retrieval.get_supported_strategies",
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
            self.assertTrue(all("graph_depth" not in payload for payload in global_payloads))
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
            patch("benchmark.run_retrieval.urllib.request.urlopen", side_effect=error),
            redirect_stdout(io.StringIO()),
        ):
            strategies = get_supported_strategies("http://retrieval", 1.0)

        self.assertEqual(strategies, LEGACY_STRATEGIES)

    def test_capabilities_choose_only_advertised_benchmark_strategies(self):
        response = io.BytesIO(json.dumps({
            "strategies": ["vector", "graph_local", "hybrid"],
        }).encode("utf-8"))
        with patch("benchmark.run_retrieval.urllib.request.urlopen", return_value=response):
            strategies = get_supported_strategies("http://retrieval", 1.0)

        self.assertEqual(strategies, LEGACY_STRATEGIES)

    def test_capabilities_enable_graph_global_when_advertised(self):
        response = io.BytesIO(json.dumps({
            "strategies": ["vector", "graph_local", "graph_global", "hybrid"],
        }).encode("utf-8"))
        with patch("benchmark.run_retrieval.urllib.request.urlopen", return_value=response):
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
        )

        self.assertEqual(got["evidence_precision_at_k"], 0.5)
        self.assertEqual(got["evidence_recall_at_k"], 1.0)
        self.assertEqual(got["fact_recall"], 1.0)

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

        got = score_response(case, response, {}, "vector")

        self.assertIsNone(got["fact_recall"])
        self.assertEqual(got["evidence_recall_at_k"], 1.0)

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

        got = score_response(case, response, {}, "graph_global")

        self.assertEqual(got["evidence_recall_at_k"], 1.0)
        self.assertEqual(got["fact_recall"], 1.0)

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
        )

        self.assertEqual(got["evidence_recall_at_k"], 1.0)
        self.assertEqual(got["fact_recall"], 1.0)

    def test_percentile95_uses_nearest_rank(self):
        self.assertEqual(percentile95([1, 2, 3, 4, 5]), 5)
        self.assertIsNone(percentile95([]))

    def test_summary_excludes_failed_requests_from_latency_metrics(self):
        records = [
            {"strategy": "vector", "category": "single_hop", "latency_ms": 100, "partial": False,
             "evidence_precision_at_k": 1.0, "evidence_recall_at_k": 1.0, "fact_recall": None},
            {"strategy": "vector", "category": "single_hop", "error": "unavailable"},
        ]

        got = summarize(records)

        self.assertEqual(got["vector"]["runs"], 1)
        self.assertEqual(got["vector"]["errors"], 1)
        self.assertEqual(got["vector"]["median_latency_ms"], 100)
        self.assertEqual(got["vector"]["by_category"]["single_hop"]["runs"], 1)


if __name__ == "__main__":
    unittest.main()
