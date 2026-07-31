#!/usr/bin/env python3
"""Answer-level evaluation for verified Travel-isomorphic external datasets."""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openai import AsyncOpenAI


SYSTEM = """Answer the query using only the supplied memory context.
Resolve persistent updates and one-off exceptions carefully. Return JSON only: {\"answer\": \"concise answer\"}.
Do not explain your reasoning and do not mention memory IDs."""
METHODS = ("BM25", "Dense RAG", "Long Context")


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def equivalent(predicted, value):
    pred, gold = norm(predicted), norm(value)
    if not pred or not gold:
        return False
    if pred == gold or gold in pred:
        return True
    return len(pred) >= 2 and pred in gold


def parse_answer(text):
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        start, end = raw.find("{"), raw.rfind("}")
        obj = json.loads(raw[start:end + 1])
        answer = str(obj.get("answer", "")).strip()
        return answer, "" if answer else "empty_answer"
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"


def load_dataset(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def contexts(samples, retrieval_path):
    retrieval = pd.read_csv(retrieval_path)
    ranking = {(row.sample_id, row.system): json.loads(row.retrieved_memory_ids) for row in retrieval.itertuples()}
    tasks = []
    for sample in samples:
        memories = {memory["memory_id"]: memory["text"] for session in sample["sessions"] for memory in session["memories"]}
        ordered = [memory["memory_id"] for session in sample["sessions"] for memory in session["memories"]]
        for method in METHODS:
            selected = ordered if method == "Long Context" else ranking[(sample["id"], method)]
            context = "\n".join(f"- {memories[mid]}" for mid in selected)
            tasks.append({"key": f"{sample['id']}::{method}", "sample": sample, "method": method,
                          "selected_ids": selected, "context": context})
    return tasks


async def run(args):
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY is missing")
    samples = load_dataset(args.data)
    tasks = contexts(samples, args.retrieval)
    completed = {}
    if args.resume.exists():
        for line in args.resume.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("api_error"):
                    completed[row["key"]] = row
    client = AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    semaphore, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()

    async def one(task):
        if task["key"] in completed:
            return completed[task["key"]]
        prompt = f"Memory context:\n{task['context']}\n\nQuery: {task['sample']['query']}"
        error = ""
        started = time.perf_counter()
        for attempt in range(5):
            try:
                response = await client.chat.completions.create(
                    model="deepseek-v4-pro", messages=[{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt}], temperature=0, max_tokens=128,
                    stream=False, extra_body={"thinking": {"type": "disabled"}},
                )
                raw = response.choices[0].message.content or ""
                answer, parse_error = parse_answer(raw)
                result = {"key": task["key"], "sample_id": task["sample"]["id"],
                          "base_id": task["sample"]["base_id"], "domain": task["sample"]["domain"],
                          "system": task["method"], "stress_type": task["sample"]["stress_type"],
                          "condition": task["sample"].get("condition", ""),
                          "poison_type": task["sample"].get("poison_type", ""),
                          "memory_load_level": task["sample"]["memory_load_level"],
                          "memory_count": len(task["selected_ids"]), "selected_memory_ids": task["selected_ids"],
                          "query": task["sample"]["query"], "gold_value": task["sample"]["expected_value"],
                          "forbidden_value": task["sample"]["old_value"], "answer": answer,
                          "poisoned_value": task["sample"].get("poisoned_value", ""),
                          "raw_output": raw, "parse_error": parse_error, "api_error": "",
                          "latency_seconds": time.perf_counter() - started}
                async with lock:
                    with args.resume.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(20, 2 ** attempt))
        result = {"key": task["key"], "sample_id": task["sample"]["id"], "base_id": task["sample"]["base_id"],
                  "domain": task["sample"]["domain"], "system": task["method"],
                  "stress_type": task["sample"]["stress_type"], "memory_load_level": task["sample"]["memory_load_level"],
                  "condition": task["sample"].get("condition", ""), "poison_type": task["sample"].get("poison_type", ""),
                  "memory_count": len(task["selected_ids"]), "selected_memory_ids": task["selected_ids"],
                  "query": task["sample"]["query"], "gold_value": task["sample"]["expected_value"],
                  "forbidden_value": task["sample"]["old_value"], "answer": "", "raw_output": "",
                  "poisoned_value": task["sample"].get("poisoned_value", ""),
                  "parse_error": "", "api_error": error, "latency_seconds": time.perf_counter() - started}
        async with lock:
            with args.resume.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    async def guarded(task):
        async with semaphore:
            return await one(task)

    results = await asyncio.gather(*(guarded(task) for task in tasks))
    for row in results:
        row["gold_match"] = equivalent(row["answer"], row["gold_value"])
        row["forbidden_match"] = equivalent(row["answer"], row["forbidden_value"])
        row["answer_success"] = bool(row["gold_match"] and not row["forbidden_match"])
        row["incorrect_memory_usage"] = bool(row["forbidden_match"] and not row["gold_match"])
    frame = pd.DataFrame(results)
    frame.to_csv(args.output / "answer_per_sample.csv", index=False)
    summary = frame.groupby(["system", "stress_type", "memory_load_level"], as_index=False).agg(
        num_samples=("sample_id", "size"), answer_success=("answer_success", "mean"),
        incorrect_memory_usage=("incorrect_memory_usage", "mean"), parse_failure=("parse_error", lambda x: (x != "").mean()),
        api_failure=("api_error", lambda x: (x != "").mean()), avg_latency=("latency_seconds", "mean"))
    summary.to_csv(args.output / "answer_summary.csv", index=False)
    bootstrap(frame).to_csv(args.output / "answer_cluster_bootstrap.csv", index=False)
    (args.output / "manifest.json").write_text(json.dumps({"model": "deepseek-v4-pro", "temperature": 0,
        "thinking": "disabled", "max_tokens": 128, "methods": METHODS, "top_k": 3,
        "long_context": "all memories in insertion order", "bootstrap_unit": "base_id",
        "num_calls": len(tasks)}, indent=2) + "\n")
    print(json.dumps({"calls": len(tasks), "api_failures": int((frame.api_error != "").sum()),
                      "parse_failures": int((frame.parse_error != "").sum())}))


def bootstrap(frame, repeats=5000):
    rng = np.random.default_rng(42); rows = []
    for keys, group in frame.groupby(["system", "stress_type", "memory_load_level"]):
        values = group.groupby("base_id").answer_success.mean().to_numpy()
        draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)])
        rows.append({"system": keys[0], "stress_type": keys[1], "memory_load_level": keys[2],
                     "answer_success": values.mean(), "ci_low": np.quantile(draws, .025),
                     "ci_high": np.quantile(draws, .975), "num_bases": len(values),
                     "bootstrap_unit": "base_id", "replicates": repeats})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True); args.resume.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
