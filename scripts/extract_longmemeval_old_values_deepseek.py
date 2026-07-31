#!/usr/bin/env python3
"""Blind structured old-value extraction for LongMemEval knowledge updates."""

import argparse
import asyncio
import csv
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI


SYSTEM = """You extract the previous value of a memory state from an older conversation.
Return JSON only with keys old_value, evidence_quote, confidence, resolvable.
The old_value must directly answer the query using only the old session. It must be concise and must not use the supplied current answer.
Set resolvable=false if the old session does not contain a supported answer. confidence is a number from 0 to 1."""


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    return json.loads(text[start:end + 1])


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


async def main_async(args):
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY is missing")
    source = list(csv.DictReader(args.input.open(encoding="utf-8")))
    completed = {}
    if args.resume.exists():
        for line in args.resume.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error") and row.get("old_value"):
                    completed[row["base_id"]] = row
    client = AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()

    async def extract(row):
        if row["base_id"] in completed:
            return completed[row["base_id"]]
        payload = {"query": row["query"], "current_answer_for_exclusion": row["current_value"],
                   "old_session": row["old_session"]}
        async with semaphore:
            last_error = ""
            for attempt in range(4):
                try:
                    response = await client.chat.completions.create(
                        model="deepseek-v4-pro",
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                        temperature=0, max_tokens=1500, stream=False,
                        reasoning_effort="high", extra_body={"thinking": {"type": "enabled"}},
                    )
                    parsed = parse_json(response.choices[0].message.content or "")
                    result = {"base_id": row["base_id"], "query": row["query"],
                              "current_value": row["current_value"],
                              "old_value": str(parsed.get("old_value", "")).strip(),
                              "evidence_quote": str(parsed.get("evidence_quote", "")).strip(),
                              "confidence": float(parsed.get("confidence", 0)),
                              "resolvable": bool(parsed.get("resolvable", False)), "error": ""}
                    async with lock:
                        with args.resume.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    return result
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    await asyncio.sleep(2 ** attempt)
            result = {"base_id": row["base_id"], "query": row["query"], "current_value": row["current_value"],
                      "old_value": "", "evidence_quote": "", "confidence": 0, "resolvable": False,
                      "error": last_error}
            async with lock:
                with args.resume.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            return result

    results = await asyncio.gather(*(extract(row) for row in source))
    source_by_id = {row["base_id"]: row for row in source}
    for result in results:
        old_session = source_by_id[result["base_id"]]["old_session"]
        result["old_differs_from_current"] = bool(norm(result["old_value"])) and norm(result["old_value"]) != norm(result["current_value"])
        result["evidence_quote_supported"] = bool(norm(result["evidence_quote"])) and norm(result["evidence_quote"]) in norm(old_session)
        result["accepted"] = bool(result["resolvable"] and result["confidence"] >= args.min_confidence
                                  and result["old_differs_from_current"] and result["evidence_quote_supported"])
    fields = list(results[0])
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(results)
    summary = {"model": "deepseek-v4-pro", "rows": len(results), "resolvable": sum(x["resolvable"] for x in results),
               "accepted": sum(x["accepted"] for x in results), "errors": sum(bool(x["error"]) for x in results),
               "min_confidence": args.min_confidence,
               "acceptance_requires": ["resolvable", "confidence threshold", "old != current", "verbatim evidence support"]}
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--min-confidence", type=float, default=.8)
    args = parser.parse_args()
    for path in (args.output, args.resume, args.summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
