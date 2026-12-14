"""Read-only acceptance probe for an already indexed pilot instance."""
import argparse
import json
import sqlite3
import time
from pathlib import Path

from bot import Bot, STRATEGIES, post


DATASET = Path(__file__).resolve().parents[1] / "benchmark/datasets/01_pilot_acme"
EXPECTED = {"06_atlas_processors.md": "Atlas Components supplied processors to Orbit.",
            "07_cedar_packaging.md": "Cedar Plastics supplied protective cases to Acme for Aurora."}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def open_sources(answer, documents):
    # Drive exactly the same callback path as Telegram, but send nothing externally.
    sent = []
    with sqlite3.connect(":memory:") as db:
        bot = Bot(db, lambda method, body: sent.append(body), None)
        bot.show_answer(1, answer)
        buttons = [row[0] for msg in sent for row in
                   msg.get("reply_markup", {}).get("inline_keyboard", [])]
        require(bool(buttons), "No source buttons")
        chunks = {c["id"]: c for c in answer["context"]}
        references = [ref for fact in answer["facts"] for ref in fact["citations"]]
        for button, ref in zip(buttons, references, strict=True):
            sent.clear()
            bot.handle({"callback_query": {"id": "test", "data": button["callback_data"],
                        "message": {"chat": {"id": 1}}}})
            opened = "".join(msg.get("text", "") for msg in sent)
            chunk = chunks[ref["chunk_id"]]
            source = chunk["metadata"]["source"]
            require(chunk["text"] in opened and ref["text"] in chunk["text"] and
                    chunk["text"].replace("\r\n", "\n") in documents[source],
                    f"Wrong opened passage: {source}")


def run(url, strategy):
    queries = [json.loads(line) for line in (DATASET / "queries.jsonl").read_text(
        encoding="utf-8").splitlines()]
    documents = {p.name: p.read_text(encoding="utf-8") for p in (DATASET / "corpus").glob("*.md")}
    for case in (q for q in queries if q["id"] in {"D02", "N04"}):
        label = case["id"]
        payload = {"query": case["query"], "strategy": strategy}
        search = post(url + "/v1/search", payload, 150)
        sources = {chunk["metadata"]["source"] for chunk in search["results"]}
        print(f"{label} search: {sorted(sources)}")
        require(set(case["gold_evidence"]) <= sources, f"{label}: missing gold documents")
        start = time.perf_counter()
        answer = post(url + "/v1/answer", payload, 150)
        print(f"{label} answer: {answer['status']}, client_ms={(time.perf_counter()-start)*1000:.1f}")
        if label == "N04":
            require(answer["status"] == "insufficient_data" and answer["facts"] == []
                    and "riverton" not in answer["answer"].lower(), "N04: attributed unrelated route")
            print("N04 sources: none")
            continue
        chunks = {c["id"]: c for c in answer["context"]}
        require(answer["status"] == "complete", "D02 incomplete")
        for source, quote in EXPECTED.items():
            require(any(quote in fact["text"] and any(
                chunks[c["chunk_id"]]["metadata"]["source"] == source and quote in c["text"]
                for c in fact["citations"]) for fact in answer["facts"]), f"D02: missing {source}")
        open_sources(answer, documents)
        print("D02 sources: original passages opened via bot callback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Isolated retrieval service URL")
    parser.add_argument("--strategy", choices=STRATEGIES, default="hybrid")
    args = parser.parse_args()
    run(args.url.rstrip("/"), args.strategy)
