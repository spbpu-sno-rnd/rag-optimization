import sqlite3
import unittest
from unittest.mock import Mock

from bot import Bot
from check_pilot import DATASET, EXPECTED, open_sources


class BotTest(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.answer = Mock()
        self.bot = Bot(sqlite3.connect(":memory:"), self.api, self.answer)

    def message(self, text):
        self.bot.handle({"message": {"chat": {"id": 41}, "text": text}})

    def click(self, chat, key):
        self.bot.handle({"callback_query": {"id": "click", "data": key,
                         "message": {"chat": {"id": chat}}}})

    def test_strategy_and_open_original_passage(self):
        self.message("/strategy vector")
        self.answer.return_value = {
            "status": "complete", "context": [{"id": "a", "document_id": "atlas",
                "text": "Atlas supplied processors to Orbit. More context."}],
            "facts": [{"text": "Atlas supplied processors to Orbit.", "citations": [
                {"chunk_id": "a", "text": "Atlas supplied processors to Orbit."}]}]}
        self.message("Who supplied Orbit?")
        self.answer.assert_called_once_with("Who supplied Orbit?", "vector")
        keyboard = self.api.call_args.args[1]["reply_markup"]["inline_keyboard"]
        key = keyboard[0][0]["callback_data"]
        self.click(42, key)
        self.assertNotIn("More context", self.api.call_args.args[1]["text"])
        self.click(41, key)
        self.assertIn("Atlas supplied processors to Orbit. More context.",
                      self.api.call_args.args[1]["text"])

    def test_unknown_answer_has_no_source(self):
        self.answer.return_value = {"status": "insufficient_data", "facts": [],
                                     "context": [], "answer": "Нет сведений."}
        self.message("Unknown?")
        self.assertNotIn("reply_markup", self.api.call_args.args[1])
        self.assertIn("Нет сведений", self.api.call_args.args[1]["text"])

    def test_open_independent_d02_sources(self):
        documents = {name: (DATASET / "corpus" / name).read_text(encoding="utf-8")
                     for name in EXPECTED}
        chunks = [{"id": name, "metadata": {"source": name}, "text": text}
                  for name, text in documents.items()]
        facts = [{"text": quote, "citations": [{"chunk_id": name, "text": quote}]}
                 for name, quote in EXPECTED.items()]
        open_sources({"status": "complete", "context": chunks, "facts": facts}, documents)

    def test_bad_second_citation_sends_only_error_and_saves_nothing(self):
        chunk = {"id": "a", "text": "Atlas supplied processors."}
        self.answer.return_value = {"status": "partial", "context": [chunk],
            "facts": [{"text": chunk["text"], "citations": [{"chunk_id": cid, "text": chunk["text"]}]}
                      for cid in ("a", "foreign")]}
        self.message("Question?")
        self.assertEqual(self.api.call_count, 1)
        self.assertIn("без проверяемых источников", self.api.call_args.args[1]["text"])
        self.assertEqual(self.bot.db.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 0)
