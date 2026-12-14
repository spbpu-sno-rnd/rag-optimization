"""Long-polling Telegram client. No third-party dependencies."""
import json
import logging
import os
import secrets
import sqlite3
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


STRATEGIES = ("hybrid", "vector", "graph_local", "graph_global")


def post(url, payload, timeout):
    request = Request(url, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


class Bot:
    def __init__(self, db, api, answer):
        self.db = db
        self.api = api
        self.answer = answer
        db.executescript("""
            CREATE TABLE IF NOT EXISTS strategies(chat INTEGER PRIMARY KEY, strategy TEXT);
            CREATE TABLE IF NOT EXISTS sources(key TEXT UNIQUE, chat INTEGER, passage TEXT);
            CREATE INDEX IF NOT EXISTS sources_chat ON sources(chat);
        """)

    def send(self, chat, text, buttons=None):
        # Even with surrogate pairs, each part fits Telegram's 4096 limit.
        for start in range(0, len(text), 2000):
            body = {"chat_id": chat, "text": text[start:start + 2000],
                    "link_preview_options": {"is_disabled": True}}
            if buttons and start + 2000 >= len(text):
                body["reply_markup"] = {"inline_keyboard": buttons}
            self.api("sendMessage", body)

    def show_answer(self, chat, result):
        status = result["status"]
        if status == "insufficient_data":
            self.send(chat, result["answer"])
            return
        chunks = {chunk["id"]: chunk for chunk in result["context"]}
        if status not in ("complete", "partial") or not result["facts"]:
            raise ValueError("invalid answer")
        messages = []
        with self.db:
            for fact in result["facts"]:
                buttons = []
                for citation in fact["citations"]:
                    chunk = chunks[citation["chunk_id"]]
                    if not fact["text"] or fact["text"] != citation["text"] or fact["text"] not in chunk["text"]:
                        raise ValueError("unverified citation")
                    name = chunk.get("metadata", {}).get("source") or chunk.get("document_id", "")
                    passage = f"{name}\nЧанк: {chunk['id']}\n\n{chunk['text']}"
                    key = secrets.token_urlsafe(16)
                    self.db.execute("INSERT INTO sources VALUES (?,?,?)", (key, chat, passage))
                    buttons.append([{"text": f"Источник {len(buttons) + 1}", "callback_data": key}])
                if not buttons:
                    raise ValueError("fact without citations")
                messages.append((fact["text"], buttons))
            self.db.execute("""DELETE FROM sources WHERE chat=? AND rowid NOT IN
                (SELECT rowid FROM sources WHERE chat=? ORDER BY rowid DESC LIMIT 512)""",
                            (chat, chat))
        if status == "partial":
            self.send(chat, "Частичный ответ: не все части вопроса подтверждены.")
        for text, buttons in messages:
            self.send(chat, text, buttons)

    def handle(self, update):
        if callback := update.get("callback_query"):
            try:
                self.api("answerCallbackQuery", {"callback_query_id": callback["id"]})
            except HTTPError as exc:
                if exc.code != 400:  # an expired callback can still open the saved source
                    raise
            message = callback.get("message")
            if message:
                chat = message["chat"]["id"]
                row = self.db.execute("SELECT passage FROM sources WHERE key=? AND chat=?",
                                      (callback.get("data"), chat)).fetchone()
                self.send(chat, row[0] if row else "Источник недоступен. Повторите вопрос.")
            return
        message = update.get("message", {})
        question = message.get("text", "").strip()
        if not question:
            return
        chat = message["chat"]["id"]
        words = question.split()
        command = words[0].partition("@")[0]
        if command in ("/start", "/help", "/strategy"):
            if command == "/strategy" and len(words) == 2 and words[1] in STRATEGIES:
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO strategies VALUES (?,?)", (chat, words[1]))
                self.send(chat, "Стратегия: " + words[1])
            else:
                self.send(chat, "Задайте вопрос. По умолчанию: hybrid. Выбор: /strategy " +
                          " | ".join(STRATEGIES))
            return
        row = self.db.execute("SELECT strategy FROM strategies WHERE chat=?", (chat,)).fetchone()
        try:
            result = self.answer(question, row[0] if row else "hybrid")
        except HTTPError as exc:
            self.send(chat, {502: "Не удалось сгенерировать ответ.", 400: "Сервис отклонил запрос."}
                      .get(exc.code, "Ошибка поиска. Попробуйте позже."))
            return
        except (URLError, TimeoutError, OSError, ValueError):
            self.send(chat, "Сервис ответов недоступен или вернул некорректные данные.")
            return
        try:
            self.show_answer(chat, result)
        except (KeyError, ValueError, TypeError):
            self.send(chat, "Сервис вернул ответ без проверяемых источников.")


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN в окружении.")
    endpoint = os.getenv("RETRIEVAL_URL", "http://127.0.0.1:8080").rstrip("/")

    def api(method, payload):
        result = post(f"https://api.telegram.org/bot{token}/{method}", payload, 45)
        if not result.get("ok"):
            raise RuntimeError("Telegram API rejected request")
        return result["result"]

    def answer(query, strategy):
        return post(endpoint + "/v1/answer", {"query": query, "strategy": strategy}, 150)

    path = Path(os.getenv("BOT_STATE_DB", str(Path.home() / ".edinorag-bot.sqlite3")))
    with sqlite3.connect(path) as db:
        bot = Bot(db, api, answer)
        offset = 0
        while True:
            try:
                updates = api("getUpdates", {"offset": offset, "timeout": 30,
                              "allowed_updates": ["message", "callback_query"]})
                for update in updates:
                    try:
                        bot.handle(update)
                    except HTTPError as exc:
                        if exc.code not in (400, 403):
                            raise
                        logging.warning("Undeliverable update: HTTP %s", exc.code)
                    offset = update["update_id"] + 1
            except (OSError, ValueError, RuntimeError) as exc:
                # Exceptions may contain the authenticated URL; log only their type.
                logging.warning("Telegram: %s", type(exc).__name__)
                time.sleep(3)


if __name__ == "__main__":
    main()
