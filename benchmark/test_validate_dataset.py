import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from benchmark.validate_dataset import (
    DatasetError,
    find_test_category_shortfalls,
    validate_queries,
)


class DatasetValidationTests(unittest.TestCase):
    def test_test_category_shortfalls_require_ten_cases_each(self):
        counts = Counter({
            "single_hop": 10,
            "multi_hop": 9,
            "distractor": 10,
            "unanswerable": 8,
        })

        self.assertEqual(
            find_test_category_shortfalls(counts),
            {"multi_hop": 1, "unanswerable": 2},
        )

    def test_duplicate_query_across_splits_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory) / "dataset"
            dataset.mkdir()
            cases = [
                {
                    "id": "Q1",
                    "split": "dev",
                    "query": "What is Acme?",
                    "category": "single_hop",
                    "answerable": True,
                    "expected_answer": "Acme is a company.",
                    "expected_entities": ["Acme"],
                    "gold_evidence": ["source.md"],
                    "required_facts": [],
                },
                {
                    "id": "Q2",
                    "split": "test",
                    "query": "  WHAT is Acme?  ",
                    "category": "single_hop",
                    "answerable": True,
                    "expected_answer": "Acme is a company.",
                    "expected_entities": ["Acme"],
                    "gold_evidence": ["source.md"],
                    "required_facts": [],
                },
            ]
            (dataset / "queries.jsonl").write_text(
                "".join(json.dumps(case) + "\n" for case in cases),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(DatasetError, "duplicate query"):
                validate_queries(
                    dataset,
                    {"source.md"},
                    {"Acme"},
                    {"acme": "Acme"},
                )


if __name__ == "__main__":
    unittest.main()
