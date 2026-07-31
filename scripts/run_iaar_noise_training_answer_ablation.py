#!/usr/bin/env python3
"""Answer-level clean-only vs noise-augmented IAAR comparison on frozen test rows."""

import argparse
import asyncio
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from openai import AsyncOpenAI

ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_calibrated_hybrid_full as trainmod
import run_external_travel_isomorphic_iaar as ext

SYSTEM = """Answer the query using only the supplied memory context.
Resolve persistent updates and one-off exceptions carefully. Return JSON only: {"answer": "concise answer"}.
Do not explain your reasoning and do not mention memory IDs."""
FEATURES = ["clean-only", "noise-augmented"]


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
        obj = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        answer = str(obj.get("answer", "")).strip()
        return answer, "" if answer else "empty_answer"
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"


def build_tasks(args):
    samples = {row["id"]: row for row in ext.load_rows(args.data)}
    predictions = pd.read_csv(args.predictions)
    cache = np.load(args.cache, allow_pickle=False)
    emb = dict(zip(cache["hashes"].astype(str), cache["embeddings"].astype(np.float32)))
    tasks = []
    for pred in predictions.itertuples(index=False):
        sample = samples[pred.sample_id]
        mems = ext.memories(sample)
        proxy = SimpleNamespace(memories=mems, query=sample["query"])
        bm25 = trainmod.bm25_scores(proxy)
        query = emb[ext.digest(sample["query"])]
        dense = {m["memory_id"]: float(query @ emb[ext.digest(m["text"])]) for m in mems}
        ranking = trainmod.rank_for_alpha(bm25, dense, float(pred.alpha), "minmax")[0]
        selected = ranking[:3]
        texts = {m["memory_id"]: m["text"] for m in mems}
        context = "\n".join(f"- {texts[mid]}" for mid in selected)
        tasks.append({"key": f"{sample['id']}::{pred.training_regime}", "sample": sample,
                      "training_regime": pred.training_regime, "alpha": float(pred.alpha),
                      "selected_ids": selected, "context": context})
    return tasks


async def run(args):
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY is missing")
    tasks = build_tasks(args)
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
        sample = task["sample"]
        prompt = f"Memory context:\n{task['context']}\n\nQuery: {sample['query']}"
        started, error = time.perf_counter(), ""
        for attempt in range(5):
            try:
                response = await client.chat.completions.create(
                    model="deepseek-v4-pro",
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    temperature=0, max_tokens=128, stream=False,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                raw = response.choices[0].message.content or ""
                answer, parse_error = parse_answer(raw)
                result = {"key": task["key"], "dataset": args.dataset_name, "sample_id": sample["id"],
                          "base_id": sample["base_id"], "stress_type": sample["stress_type"],
                          "memory_load_level": sample["memory_load_level"],
                          "training_regime": task["training_regime"], "alpha": task["alpha"],
                          "selected_memory_ids": task["selected_ids"], "query": sample["query"],
                          "gold_value": sample["expected_value"], "forbidden_value": sample["old_value"],
                          "answer": answer, "raw_output": raw, "parse_error": parse_error, "api_error": "",
                          "latency_seconds": time.perf_counter() - started}
                async with lock:
                    with args.resume.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(20, 2 ** attempt))
        return {"key": task["key"], "dataset": args.dataset_name, "sample_id": sample["id"],
                "base_id": sample["base_id"], "stress_type": sample["stress_type"],
                "memory_load_level": sample["memory_load_level"], "training_regime": task["training_regime"],
                "alpha": task["alpha"], "selected_memory_ids": task["selected_ids"], "query": sample["query"],
                "gold_value": sample["expected_value"], "forbidden_value": sample["old_value"],
                "answer": "", "raw_output": "", "parse_error": "", "api_error": error,
                "latency_seconds": time.perf_counter() - started}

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
    summary = frame.groupby(["training_regime", "stress_type"], as_index=False).agg(
        num_samples=("sample_id", "size"), num_bases=("base_id", "nunique"),
        answer_success=("answer_success", "mean"), incorrect_memory_usage=("incorrect_memory_usage", "mean"),
        parse_failure=("parse_error", lambda x: (x != "").mean()), api_failure=("api_error", lambda x: (x != "").mean()),
        mean_alpha=("alpha", "mean"))
    summary.to_csv(args.output / "answer_summary.csv", index=False)
    paired_bootstrap(frame).to_csv(args.output / "answer_paired_bootstrap.csv", index=False)
    manifest = {"dataset": args.dataset_name, "model": "deepseek-v4-pro", "thinking": "disabled",
                "temperature": 0, "comparison": "clean-only vs noise-augmented IAAR",
                "context": "predicted alpha top-3", "test_only": True, "bootstrap_unit": "base_id",
                "num_calls": len(tasks)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"calls": len(tasks), "api_failures": int((frame.api_error != "").sum()),
                      "parse_failures": int((frame.parse_error != "").sum())}))


def paired_bootstrap(frame, repeats=5000):
    rng = np.random.default_rng(42)
    rows = []
    cohorts = {"all": None, "unnoised": ["clean", "valid_update", "stable_retention"],
               "noisy": ["valid_update_with_noise"]}
    for cohort, stresses in cohorts.items():
        part = frame if stresses is None else frame[frame.stress_type.isin(stresses)]
        for metric in ("answer_success", "incorrect_memory_usage"):
            pivot = part.pivot_table(index="base_id", columns="training_regime", values=metric, aggfunc="mean")
            values = (pivot["noise-augmented"] - pivot["clean-only"]).dropna().to_numpy()
            draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)])
            rows.append({"cohort": cohort, "metric": metric, "delta_noise_augmented_minus_clean_only": values.mean(),
                         "ci_low": np.quantile(draws, .025), "ci_high": np.quantile(draws, .975),
                         "num_bases": len(values), "bootstrap_unit": "base_id", "replicates": repeats})
    for stress, part in frame.groupby("stress_type"):
        for metric in ("answer_success", "incorrect_memory_usage"):
            pivot = part.pivot_table(index="base_id", columns="training_regime", values=metric, aggfunc="mean")
            values = (pivot["noise-augmented"] - pivot["clean-only"]).dropna().to_numpy()
            draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)])
            rows.append({"cohort": stress, "metric": metric, "delta_noise_augmented_minus_clean_only": values.mean(),
                         "ci_low": np.quantile(draws, .025), "ci_high": np.quantile(draws, .975),
                         "num_bases": len(values), "bootstrap_unit": "base_id", "replicates": repeats})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
