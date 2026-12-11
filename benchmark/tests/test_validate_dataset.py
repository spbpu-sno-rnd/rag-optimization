import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmark.src import validate_dataset
from benchmark.src.validate_dataset import (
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
            "global": 1,
        })

        self.assertEqual(
            find_test_category_shortfalls(counts),
            {"multi_hop": 1, "unanswerable": 2},
        )

    def test_answerable_global_case_requires_evidence_from_multiple_documents(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory) / "dataset"
            dataset.mkdir()
            case = {
                "id": "G01",
                "split": "test",
                "query": "What themes connect the organizations across the corpus?",
                "category": "global",
                "answerable": True,
                "expected_answer": "The organizations are connected through supply relationships.",
                "expected_entities": [],
                "gold_evidence": ["source-a.md", "source-b.md"],
                "required_facts": [{
                    "source_entity": "Acme",
                    "relation_type": "partnered_with",
                    "target_entity": "Northstar",
                    "evidence_source": "source-a.md",
                }],
            }
            queries_path = dataset / "queries.jsonl"

            queries_path.write_text(json.dumps(case) + "\n", encoding="utf-8")
            count, categories, _ = validate_queries(
                dataset,
                {"source-a.md", "source-b.md"},
                {"Acme", "Northstar"},
                {},
            )
            self.assertEqual(count, 1)
            self.assertEqual(categories, Counter({"global": 1}))

            case["gold_evidence"] = ["source-a.md"]
            queries_path.write_text(json.dumps(case) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, "at least two gold_evidence files"):
                validate_queries(
                    dataset,
                    {"source-a.md", "source-b.md"},
                    {"Acme", "Northstar"},
                    {},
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

    def test_medical_named_dataset_contributes_to_aggregate_test_coverage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpus = root / "03_medical_records" / "corpus"
            corpus.mkdir(parents=True)
            (corpus / "source.md").write_text("Synthetic source.\n", encoding="utf-8")
            (corpus / "aliases.json").write_text("{}\n", encoding="utf-8")

            categories = ["single_hop", "multi_hop",
                          "distractor", "unanswerable", "global"]
            queries = [
                {
                    "id": f"MED_{index}",
                    "split": "test",
                    "query": f"Unique synthetic query {index}?",
                    "category": category,
                    "answerable": False,
                    "expected_answer": None,
                    "expected_entities": [],
                    "gold_evidence": [],
                    "required_facts": [],
                }
                for index, category in enumerate(categories)
            ]
            (corpus.parent / "queries.jsonl").write_text(
                "".join(json.dumps(query) + "\n" for query in queries),
                encoding="utf-8",
            )

            stdout = io.StringIO()
            with (
                patch.object(validate_dataset, "DATASETS", root),
                patch.object(validate_dataset, "PREPARED_ROOT",
                             root / "prepared"),
                patch("sys.argv", ["validate_dataset.py"]),
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                result = validate_dataset.main()

            self.assertEqual(result, 1)
            self.assertIn("Included test cases by category:",
                          stdout.getvalue())
            for category in categories:
                self.assertIn(f"'{category}': 1", stdout.getvalue())

    def test_native_text_dataset_ignores_stale_prepared_corpus(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset = root / "03_medical_records"
            corpus = dataset / "corpus"
            corpus.mkdir(parents=True)
            (corpus / "source.md").write_text("Synthetic source.\n", encoding="utf-8")
            (corpus / "aliases.json").write_text("{}\n", encoding="utf-8")
            query = {
                "id": "MED_N01",
                "split": "test",
                "query": "Unanswerable synthetic question?",
                "category": "unanswerable",
                "answerable": False,
                "expected_answer": None,
                "expected_entities": [],
                "gold_evidence": [],
                "required_facts": [],
            }
            (dataset / "queries.jsonl").write_text(
                json.dumps(query) + "\n",
                encoding="utf-8",
            )

            prepared = root / "prepared" / dataset.name
            prepared_corpus = prepared / "corpus"
            prepared_corpus.mkdir(parents=True)
            (prepared_corpus /
             "aliases.json").write_text('{"stale": []}\n', encoding="utf-8")
            (prepared / "manifest.json").write_text(
                json.dumps({"dataset": dataset.name, "files": []}),
                encoding="utf-8",
            )

            with (
                patch.object(validate_dataset, "PREPARED_ROOT",
                             root / "prepared"),
                redirect_stdout(io.StringIO()),
            ):
                ingestion_ready = validate_dataset.audit_dataset(dataset)

            self.assertTrue(ingestion_ready)


if __name__ == "__main__":
    unittest.main()
