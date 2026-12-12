import json
import tempfile
import unittest
from pathlib import Path

from benchmark.src import generate_charts


class ChartTests(unittest.TestCase):
    def test_category_and_latency_charts_are_generated(self):
        summary = {
            "dataset": "demo",
            "split": "test",
            "query_count": 2,
            "limit": 10,
            "strategies": ["vector", "hybrid"],
            "metrics": {
                "vector": {
                    "median_latency_ms": 100.0,
                    "mean_document_recall_at_10": 0.5,
                    "by_category": {
                        "single_hop": {"mean_document_recall_at_10": 0.7},
                        "multi_hop": {"mean_document_recall_at_10": 0.3},
                    },
                },
                "hybrid": {
                    "median_latency_ms": 120.0,
                    "mean_document_recall_at_10": 0.8,
                    "by_category": {
                        "single_hop": {"mean_document_recall_at_10": 0.8},
                        "multi_hop": {"mean_document_recall_at_10": 0.8},
                    },
                },
            },
        }
        records = [{
            "strategy": "hybrid",
            "category": "multi_hop",
            "graph_fact_recall_at_10": 1.0,
        }]
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            paths = [
                generate_charts.plot_category_quality([summary], output_dir),
                generate_charts.plot_latency_quality([summary], output_dir),
                generate_charts.plot_domain_heatmap([summary], output_dir),
                generate_charts.plot_fact_coverage(records, 10, output_dir),
            ]
            existing = [path for path in paths if path is not None]
            self.assertEqual(len(existing), 4)
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in existing))


if __name__ == "__main__":
    unittest.main()
