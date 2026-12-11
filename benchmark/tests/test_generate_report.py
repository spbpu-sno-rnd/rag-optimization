import json
import tempfile
import unittest
from pathlib import Path

from benchmark.src.generate_report import bootstrap_difference, generate_report, paired_values


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"case_id": "1", "iteration": 1, "strategy": "vector", "category": "single_hop", "document_recall_at_10": 0.5,
                "document_mrr_at_10": 0.5, "graph_fact_recall_at_10": None, "latency_ms": 100},
            {"case_id": "1", "iteration": 1, "strategy": "hybrid", "category": "single_hop",
                "document_recall_at_10": 1.0, "document_mrr_at_10": 1.0, "graph_fact_recall_at_10": 1.0, "latency_ms": 120},
            {"case_id": "2", "iteration": 1, "strategy": "vector", "category": "multi_hop", "document_recall_at_10": 0.0,
                "document_mrr_at_10": 0.0, "graph_fact_recall_at_10": None, "latency_ms": 100},
            {"case_id": "2", "iteration": 1, "strategy": "hybrid", "category": "multi_hop", "document_recall_at_10": 1.0,
                "document_mrr_at_10": 0.5, "graph_fact_recall_at_10": 1.0, "latency_ms": 110},
        ]
        self.summary = {
            "dataset": "demo",
            "split": "test",
            "query_count": 2,
            "repeat": 1,
            "limit": 10,
            "strategies": ["vector", "hybrid"],
            "metrics": {
                "vector": {"observations": 2, "errors": 0, "partial_runs": 0, "median_latency_ms": 100.0, "mean_document_recall_at_10": 0.25, "mean_document_mrr_at_10": 0.25, "mean_graph_fact_recall_at_10": None},
                "hybrid": {"observations": 2, "errors": 0, "partial_runs": 0, "median_latency_ms": 115.0, "mean_document_recall_at_10": 1.0, "mean_document_mrr_at_10": 0.75, "mean_graph_fact_recall_at_10": 1.0},
            },
        }

    def test_paired_bootstrap_and_category_report(self):
        pairs = paired_values(self.records, "vector",
                              "hybrid", "document_recall_at_10")
        self.assertEqual(pairs, [(0.5, 1.0), (0.0, 1.0)])
        result = bootstrap_difference(pairs, 500, 7)
        self.assertIsNotNone(result)
        report = generate_report(
            self.summary, self.records, None, "vector", 500, 7, 0.05, 0.20)
        self.assertIn("Парные различия к baseline", report)
        self.assertIn("`single_hop`", report)
        self.assertIn("критерий выполнен", report)
        self.assertIn("Answer-run отсутствует", report)

    def test_cli_writes_report(self):
        from benchmark.src import generate_report as module
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            results_path = root / "results.jsonl"
            output_path = root / "RESULTS.generated.md"
            summary_path.write_text(json.dumps(self.summary), encoding="utf-8")
            results_path.write_text(
                "".join(json.dumps(record) + "\n" for record in self.records),
                encoding="utf-8",
            )
            import sys
            old_argv = sys.argv
            try:
                sys.argv = [
                    "generate_report.py",
                    str(summary_path),
                    str(results_path),
                    "--output",
                    str(output_path),
                ]
                result = module.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(result, 0)
            self.assertTrue(output_path.is_file())


if __name__ == "__main__":
    unittest.main()
