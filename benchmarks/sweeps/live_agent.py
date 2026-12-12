"""A model answers BIRD questions by calling the server's SQL tool, live. Every result reaches the client through the
selector; the model is shown the first rows. The calls the model made are written in the layout of BIRD's dev.json, so
benchmarks/scripts/run_tables_netem.sh (DATASET=live) can send the same results over shaped links in every setting.

    VERTEX_API_KEY=... .venv/bin/python -m benchmarks.sweeps.live_agent --model gemini-2.5-flash --limit 1534 --out results/live

A --model whose name starts with gemini goes to Vertex AI in express mode with the key in VERTEX_API_KEY. Any other
model is reached over the OpenAI chat API: Ollama by default, or the endpoint given with --llm-url, with the key read
from the variable named by --key-env. --max-tokens stops the run before the next question once that many tokens
(prompt and completion, as the endpoint reports them) have been used.

    turns.csv   one row per call to the model: seconds, tokens, and the tool call that followed with its delivery
    tasks.csv   one row per question: turns, seconds in the model and in delivery, whether the last result equals the gold query's
    calls.json  the SQL of every tool call that returned a result
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sqlite3
import time
from pathlib import Path

import httpx

from benchmarks.sweeps.table_transport import connect, selector_result

SYSTEM = ("You answer questions about a SQLite database. Call run_sql with one SQLite query to get the answer; you are shown the "
          "first rows of each result. If a query fails or its result does not answer the question, call run_sql again with a "
          "corrected query. When the last result answers the question, reply with the single word DONE.")
TOOLS = [{"type": "function", "function": {
    "name": "run_sql", "description": "Run one SQLite query on the database and return its result.",
    "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}}]
TURNS = ("question_id", "turn", "model_s", "prompt_tokens", "completion_tokens", "sql_ok", "n_rows", "delivery_s", "chosen")
TASKS = ("question_id", "db_id", "difficulty", "turns", "calls", "model_s", "delivery_s", "prompt_tokens", "completion_tokens", "correct")


def schema(db: Path) -> str:
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return "\n".join(row[0] for row in con.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"))


def gold_rows(db: Path, sql: str, seconds: float = 60.0):
    """The gold query's rows as a set, or None if it fails or runs longer than `seconds`."""
    deadline = time.monotonic() + seconds
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        con.set_progress_handler(lambda: time.monotonic() > deadline, 100_000)
        try:
            return {tuple(row) for row in con.execute(sql)}
        except sqlite3.Error:
            return None


def local_reply(db: Path, sql: str) -> str:
    """What to tell the model when the server's tool failed: the server hides the cause, and it refuses an empty result."""
    deadline = time.monotonic() + 30.0
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        con.set_progress_handler(lambda: time.monotonic() > deadline, 100_000)
        try:
            return "0 rows" if con.execute(sql).fetchone() is None else "error: the query could not be run"
        except sqlite3.Error as exc:
            return f"error: {str(exc)[:300]}"


def as_rows(result) -> list:
    records = result if isinstance(result, list) else result.to_pylist()
    return [tuple(record.values()) for record in records]


def shown(rows: list, limit: int) -> str:
    text = json.dumps(rows[:limit], default=str)
    return f"{len(rows)} rows" + (f", the first {limit}" if len(rows) > limit else "") + f": {text[:6000]}"


VERTEX = "https://aiplatform.googleapis.com/v1/publishers/google/models"


async def ask_vertex(llm, model: str, messages: list) -> tuple:
    """`ask` for a Gemini model on Vertex AI in express mode (key in VERTEX_API_KEY), in and out in the OpenAI shapes."""
    contents = []
    for m in messages[1:]:
        if m["role"] == "tool":
            contents.append({"role": "user", "parts": [{"functionResponse": {"name": "run_sql", "response": {"result": m["content"]}}}]})
        else:
            contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": m.get("parts") or [{"text": m["content"]}]})
    body = {"systemInstruction": {"parts": [{"text": messages[0]["content"]}]}, "contents": contents,
            "tools": [{"functionDeclarations": [tool["function"] for tool in TOOLS]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 2000, "thinkingConfig": {"thinkingBudget": 0}}}
    started = time.perf_counter()
    for attempt in range(6):
        try:
            response = await llm.post(f"{VERTEX}/{model}:generateContent", json=body, params={"key": os.environ["VERTEX_API_KEY"]})
        except httpx.TransportError:
            await asyncio.sleep(2 ** attempt)
            continue
        if response.status_code in (429, 500, 503):
            await asyncio.sleep(2 ** attempt)
            started = time.perf_counter()
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"Vertex answered {response.status_code}: {response.text[:200]}")
        break
    else:
        raise RuntimeError("Vertex request kept failing after 6 attempts")
    seconds, reply = time.perf_counter() - started, response.json()
    parts = (reply.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
    calls = [{"id": "call", "function": {"name": p["functionCall"]["name"], "arguments": json.dumps(p["functionCall"].get("args") or {})}}
             for p in parts if "functionCall" in p]
    usage = reply.get("usageMetadata") or {}
    message = {"content": "".join(p.get("text", "") for p in parts), "tool_calls": calls, "parts": parts}
    return message, seconds, {"prompt_tokens": usage.get("promptTokenCount", 0),
                              "completion_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)}


async def ask(llm, model: str, messages: list) -> tuple:
    if model.startswith("gemini"):
        return await ask_vertex(llm, model, messages)
    started = time.perf_counter()
    response = await llm.post("/chat/completions", json={"model": model, "messages": messages, "tools": TOOLS, "temperature": 0})
    response.raise_for_status()
    body = response.json()
    return body["choices"][0]["message"], time.perf_counter() - started, body.get("usage") or {}


async def answer(question: dict, db: Path, llm, args, session, http) -> tuple:
    """(rows for turns.csv, row for tasks.csv, the calls that returned a result)."""
    asked = f"{schema(db)}\n\nQuestion: {question['question']}\nHint: {question.get('evidence', '')}"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": asked}]
    turns, calls, last = [], [], None
    for turn in range(args.max_turns):
        message, model_s, usage = await ask(llm, args.model, messages)
        row = {"question_id": question["question_id"], "turn": turn, "model_s": round(model_s, 3), "sql_ok": "", "n_rows": "", "delivery_s": "",
               "chosen": "", "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}
        turns.append(row)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            break
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": tool_calls[:1],
                         **({"parts": [p for p in message["parts"] if "functionCall" not in p or p is next(
                             q for q in message["parts"] if "functionCall" in q)]} if "parts" in message else {})})
        try:
            sql = json.loads(tool_calls[0]["function"]["arguments"])["sql"]
            started = time.perf_counter()
            result, chosen = await selector_result(session, http, ("bird_query_run_inline", {
                "db_id": question["db_id"], "sql": sql, "max_rows": 500_000, "optimization_target": "min_latency"}))
            last = as_rows(result)
            row.update(sql_ok=1, n_rows=len(last), delivery_s=round(time.perf_counter() - started, 6), chosen=chosen)
            calls.append({"question_id": f"{question['question_id']}-{turn}", "db_id": question["db_id"], "SQL": sql})
            reply = shown(last, args.rows_shown)
        except Exception as exc:
            reply = local_reply(db, sql) if isinstance(exc, RuntimeError) else f"error: {str(exc)[:300]}"
            if reply == "0 rows":
                last = []
            row.update(sql_ok=0, n_rows=0 if reply == "0 rows" else "")
        messages.append({"role": "tool", "tool_call_id": tool_calls[0].get("id", "call"), "content": reply})
    gold = gold_rows(db, question["SQL"])
    task = {"question_id": question["question_id"], "db_id": question["db_id"], "difficulty": question.get("difficulty", ""), "turns": len(turns),
            "calls": len(calls), "model_s": round(sum(t["model_s"] for t in turns), 3),
            "delivery_s": round(sum(t["delivery_s"] or 0 for t in turns), 6),
            "prompt_tokens": sum(t["prompt_tokens"] for t in turns), "completion_tokens": sum(t["completion_tokens"] for t in turns),
            "correct": "" if gold is None else int(last is not None and set(last) == gold)}
    return turns, task, calls


async def run(args) -> None:
    questions = json.loads(Path(args.dev).read_text())
    questions = questions[::max(1, len(questions) // args.limit)][:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get(args.key_env, "") if args.key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    turns, tasks, calls, used = [], [], [], 0
    async with httpx.AsyncClient(base_url=args.llm_url, headers=headers, timeout=600.0) as llm, \
            connect(args.url, "") as (session, http, _):
        for question in questions:
            if args.max_tokens and used >= args.max_tokens:
                print(f"stopped at the token limit after {len(tasks)} questions", flush=True)
                break
            db = Path(args.db_root) / question["db_id"] / f"{question['db_id']}.sqlite"
            try:
                rows, task, made = await answer(question, db, llm, args, session, http)
            except Exception as exc:
                print(f"skip {question['question_id']}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                continue
            turns += rows
            tasks.append(task)
            calls += made
            used += task["prompt_tokens"] + task["completion_tokens"]
            print(f"{question['question_id']}: {task['turns']} turns, model {task['model_s']:.1f} s, delivery {task['delivery_s']:.3f} s, "
                  f"correct {task['correct']}, {used:,} tokens so far", flush=True)
            for name, fields, data in (("turns.csv", TURNS, turns), ("tasks.csv", TASKS, tasks)):
                with open(out / name, "w", newline="") as fh:
                    writer = csv.DictWriter(fh, fields)
                    writer.writeheader()
                    writer.writerows(data)
            (out / "calls.json").write_text(json.dumps(calls, indent=1))
    graded = [t for t in tasks if t["correct"] != ""]
    print(f"{len(tasks)} questions, {len(calls)} calls, {sum(t['correct'] for t in graded)}/{len(graded)} correct, {used:,} tokens")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/dev_20240627/dev.json")
    ap.add_argument("--db-root", default="data/dev_20240627/dev_databases")
    ap.add_argument("--limit", type=int, default=150, help="questions, taken evenly across the file")
    ap.add_argument("--url", default="http://localhost:8000", help="the MCP server")
    ap.add_argument("--llm-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="qwen2.5:32b")
    ap.add_argument("--key-env", default="", help="name of the environment variable holding the endpoint's key")
    ap.add_argument("--max-tokens", type=int, default=0, help="stop before the next question once this many tokens are used")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--rows-shown", type=int, default=20)
    ap.add_argument("--out", default="results/live")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
