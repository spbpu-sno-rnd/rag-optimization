import json
import http.client
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.src import run_answer_evaluation


ANSWERABLE_CASE = {
    "id": "Q1",
    "split": "test",
    "category": "single_hop",
    "query": "Where did Acme launch?",
    "answerable": True,
    "expected_answer": "Acme launched in Riverton.",
    "gold_evidence": ["launch.md"],
}
UNANSWERABLE_CASE = {
    "id": "Q2",
    "split": "test",
    "category": "unanswerable",
    "query": "What was Acme's office number?",
    "answerable": False,
    "expected_answer": None,
    "gold_evidence": [],
}
ANSWER_RESULT = {
    "answer": "Acme launched in Riverton.",
    "context": [{"id": "chunk-1", "text": "Acme launched in Riverton.", "metadata": {"source": "launch.md"}}],
    "graph_facts": [],
}
ANSWERABLE_SCORES = {
    "correctness": 1.0,
    "faithfulness": 1.0,
    "answer_relevance": 1.0,
    "is_refusal": False,
    "correctness_reason": "Matches the reference.",
    "faithfulness_reason": "Supported by chunk-1.",
    "relevance_reason": "Answers the question.",
    "refusal_reason": "The answer is not a refusal.",
}
UNANSWERABLE_SCORES = {
    "correctness": None,
    "faithfulness": None,
    "answer_relevance": None,
    "is_refusal": True,
    "correctness_reason": "Not applicable.",
    "faithfulness_reason": "Not applicable.",
    "relevance_reason": "Not applicable.",
    "refusal_reason": "The model says the context is insufficient.",
}


class AnswerEvaluationTests(unittest.TestCase):
    def test_remote_disconnected_is_reported_as_service_error(self):
        request = patch(
            "benchmark.src.run_answer_evaluation.urllib.request.urlopen",
            side_effect=http.client.RemoteDisconnected(
                "Remote end closed connection"
            ),
        )
        with request:
            with self.assertRaisesRegex(
                RuntimeError,
                "closed the connection without a response",
            ):
                run_answer_evaluation.post_json(
                    "http://retrieval/v1/answer",
                    {"query": "test"},
                    5,
                    "answer API",
                )

    @patch("benchmark.src.run_answer_evaluation.judge_answer", return_value=ANSWERABLE_SCORES)
    def test_answerable_case_scores_answer_and_refusal_separately(self, judge):
        got = run_answer_evaluation.evaluate_answer(
            ANSWERABLE_CASE, ANSWER_RESULT, "http://ollama", "judge-model", 5
        )

        self.assertEqual(got["correctness"], 1.0)
        self.assertEqual(got["faithfulness"], 1.0)
        self.assertEqual(got["answer_relevance"], 1.0)
        self.assertIsNone(got["refusal_correctness"])
        self.assertEqual(got["answerability_decision_accuracy"], 1.0)
        self.assertFalse(got["empty_answer"])
        self.assertEqual(got["judge"]["model"], "judge-model")
        judge.assert_called_once()

    @patch("benchmark.src.run_answer_evaluation.judge_answer", return_value=UNANSWERABLE_SCORES)
    def test_unanswerable_case_scores_abstention_without_answer_quality_scores(self, judge):
        result = dict(
            ANSWER_RESULT, answer="I cannot answer from the supplied context.")
        got = run_answer_evaluation.evaluate_answer(
            UNANSWERABLE_CASE, result, "http://ollama", "judge-model", 5
        )

        self.assertIsNone(got["correctness"])
        self.assertIsNone(got["faithfulness"])
        self.assertIsNone(got["answer_relevance"])
        self.assertEqual(got["refusal_correctness"], 1.0)
        self.assertEqual(got["answerability_decision_accuracy"], 1.0)
        judge.assert_called_once()

    def test_empty_answers_are_scored_without_calling_the_judge(self):
        for case, want_correctness, want_refusal, want_decision in (
            (ANSWERABLE_CASE, 0.0, None, 0.0),
            (UNANSWERABLE_CASE, None, 1.0, 1.0),
        ):
            with self.subTest(answerable=case["answerable"]):
                result = dict(ANSWER_RESULT, answer="  ")
                with patch("benchmark.src.run_answer_evaluation.judge_answer") as judge:
                    got = run_answer_evaluation.evaluate_answer(
                        case, result, "http://ollama", "judge-model", 5
                    )
                self.assertTrue(got["empty_answer"])
                self.assertEqual(got["correctness"], want_correctness)
                self.assertEqual(got["refusal_correctness"], want_refusal)
                self.assertEqual(
                    got["answerability_decision_accuracy"], want_decision)
                self.assertFalse(judge.called)

    @patch(
        "benchmark.src.run_answer_evaluation.post_json",
        side_effect=RuntimeError(
            "could not reach Ollama judge: connection refused"),
    )
    def test_judge_unavailability_is_reported_as_evaluation_error(self, _post_json):
        with self.assertRaisesRegex(
            run_answer_evaluation.EvaluationError,
            "could not reach Ollama judge",
        ):
            run_answer_evaluation.evaluate_answer(
                ANSWERABLE_CASE, ANSWER_RESULT, "http://ollama", "judge-model", 5
            )

    @patch("benchmark.src.run_answer_evaluation.post_json")
    def test_judge_rejects_invalid_scores(self, post_json):
        post_json.return_value = {
            "message": {
                "content": (
                    '{"correctness":2,"faithfulness":1,"answer_relevance":1,'
                    '"is_refusal":false,"correctness_reason":"","faithfulness_reason":"",'
                    '"relevance_reason":"","refusal_reason":""}'
                )
            }
        }
        with self.assertRaisesRegex(run_answer_evaluation.EvaluationError, "between 0 and 1"):
            run_answer_evaluation.judge_answer(
                "http://ollama", "judge-model", ANSWERABLE_CASE, "answer", [], [], 5
            )

    @patch("benchmark.src.run_answer_evaluation.post_json")
    def test_judge_receives_reference_and_exact_retrieved_context(self, post_json):
        post_json.return_value = {
            "model": "qwen2.5:3b",
            "message": {"content": json.dumps(ANSWERABLE_SCORES)},
        }
        got = run_answer_evaluation.judge_answer(
            "http://ollama",
            "qwen2.5:3b",
            ANSWERABLE_CASE,
            ANSWER_RESULT["answer"],
            ANSWER_RESULT["context"],
            ANSWER_RESULT["graph_facts"],
            5,
        )

        payload = post_json.call_args.args[1]
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertEqual(payload["options"]["temperature"], 0)
        judge_input = json.loads(payload["messages"][1]["content"])
        self.assertEqual(judge_input["expected_answer"],
                         ANSWERABLE_CASE["expected_answer"])
        self.assertEqual(judge_input["gold_evidence"],
                         ANSWERABLE_CASE["gold_evidence"])
        self.assertEqual(judge_input["context"], ANSWER_RESULT["context"])
        self.assertEqual(got["_model_version"], "qwen2.5:3b")

    @patch("benchmark.src.run_answer_evaluation.judge_answer", return_value=UNANSWERABLE_SCORES)
    def test_summary_separates_unanswerable_refusals(self, _judge):
        evaluation = run_answer_evaluation.evaluate_answer(
            UNANSWERABLE_CASE,
            dict(ANSWER_RESULT, answer="I cannot answer."),
            "http://ollama",
            "judge-model",
            5,
        )
        records = [{
            "strategy": "hybrid",
            "category": "unanswerable",
            "answerable": False,
            "evaluation": evaluation,
        }]

        got = run_answer_evaluation.summarize(records)

        self.assertEqual(got["hybrid"]["mean_refusal_correctness"], 1.0)
        self.assertEqual(got["hybrid"]["answerability_decision_accuracy"], 1.0)
        self.assertEqual(got["hybrid"]["unanswerable_refusal_rate"], 1.0)
        self.assertIsNone(got["hybrid"]["mean_correctness"])

    @patch("benchmark.src.run_answer_evaluation.get_supported_strategies", return_value=("vector",))
    @patch(
        "benchmark.src.run_answer_evaluation.post_answer",
        return_value={
            "answer": "Acme launched in Riverton.",
            "context": [],
            "graph_facts": [],
            "generation": {
                "model": "qwen2.5:3b",
                "model_version": "qwen2.5:3b",
                "prompt_version": "rag-answer-v1",
                "temperature": 0,
            },
        },
    )
    @patch(
        "benchmark.src.run_answer_evaluation.judge_answer",
        side_effect=run_answer_evaluation.EvaluationError("judge unavailable"),
    )
    def test_runner_persists_evaluator_errors_without_scores(
        self, _judge, _post_answer, _strategies
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            datasets = root / "datasets"
            dataset = datasets / "testset"
            dataset.mkdir(parents=True)
            (dataset / "queries.jsonl").write_text(
                json.dumps(ANSWERABLE_CASE) + "\n",
                encoding="utf-8",
            )
            output_dir = root / "results"
            with (
                patch("benchmark.src.run_answer_evaluation.DATASETS", datasets),
                patch(
                    "sys.argv",
                    [
                        "run_answer_evaluation.py",
                        "testset",
                        "--output-dir",
                        str(output_dir),
                    ],
                ),
            ):
                result = run_answer_evaluation.main()

            self.assertEqual(result, 1)
            result_path = next(output_dir.glob("*.jsonl"))
            record = json.loads(result_path.read_text(
                encoding="utf-8").splitlines()[0])
            self.assertEqual(record["evaluation_error"], "judge unavailable")
            self.assertNotIn("evaluation", record)
            summary_path = next(output_dir.glob("*.summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["metrics"]["vector"]
                             ["evaluation_errors"], 1)
            self.assertEqual(summary["metrics"]["vector"]["evaluated"], 0)
            self.assertEqual(summary["metrics"]
                             ["vector"]["answerable_cases"], 1)


if __name__ == "__main__":
    unittest.main()
