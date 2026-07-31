#!/usr/bin/env python3
"""Native-4096 encoder-swap retrieval robustness for the MemoryArena appendix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


DEFAULT_INSTRUCTION = (
    "Given a memory-state query, retrieve memories that contain the information "
    "needed to answer the query."
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def visible_memories(sample: dict[str, Any]) -> list[dict[str, Any]]:
    memories: list[dict[str, Any]] = []
    for session_index, session in enumerate(sample.get("sessions", [])):
        for memory_index, memory in enumerate(session.get("memories", [])):
            item = dict(memory)
            item["session_index"] = session_index
            item["memory_index"] = memory_index
            memories.append(item)
    return memories


def stable_hash(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


class NativeEncoder:
    def __init__(
        self,
        model_id: str,
        device: str,
        max_length: int,
        instruction: str,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.max_length = max_length
        self.instruction = instruction
        self.kind = self._detect_kind(model_id)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            padding_side="left",
        )
        self.model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def _detect_kind(model_id: str) -> str:
        lowered = model_id.lower()
        if "nv-embed" in lowered:
            return "nv_embed"
        if any(name in lowered for name in ("e5-mistral", "sfr-embedding", "linq-embed")):
            return "mistral_last_token"
        if "gte-qwen" in lowered or "qwen3-embedding" in lowered:
            return "qwen_last_token"
        raise ValueError(f"No registered native pooling protocol for {model_id}")

    def format_queries(self, texts: list[str]) -> list[str]:
        return [f"Instruct: {self.instruction}\nQuery: {text}" for text in texts]

    def encode(self, texts: list[str], batch_size: int, is_query: bool) -> np.ndarray:
        formatted = self.format_queries(texts) if is_query and self.kind != "nv_embed" else texts
        outputs: list[np.ndarray] = []
        for start in range(0, len(formatted), batch_size):
            batch_texts = formatted[start : start + batch_size]
            if self.kind == "nv_embed":
                instruction = (
                    f"Instruct: {self.instruction}\nQuery: " if is_query else ""
                )
                with torch.inference_mode():
                    vectors = self.model.encode(
                        batch_texts,
                        instruction=instruction,
                        max_length=self.max_length,
                    )
                    vectors = F.normalize(vectors.float(), p=2, dim=1)
            else:
                tokens = self.tokenizer(
                    batch_texts,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                with torch.inference_mode():
                    model_output = self.model(**tokens)
                    vectors = last_token_pool(model_output.last_hidden_state, tokens["attention_mask"])
                    vectors = F.normalize(vectors.float(), p=2, dim=1)
            outputs.append(vectors.cpu().numpy().astype(np.float32))
            print(
                json.dumps(
                    {
                        "phase": "query" if is_query else "document",
                        "encoded": min(start + batch_size, len(formatted)),
                        "total": len(formatted),
                    }
                ),
                flush=True,
            )
        matrix = np.concatenate(outputs, axis=0) if outputs else np.empty((0, 4096), np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != 4096:
            raise RuntimeError(f"Expected native 4096-dimensional embeddings, got {matrix.shape}")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=2e-4):
            raise RuntimeError(
                f"L2 normalization failed: min={norms.min():.6f}, max={norms.max():.6f}"
            )
        return matrix


def encode_cached(
    encoder: NativeEncoder,
    texts: list[str],
    cache_path: Path,
    batch_size: int,
    is_query: bool,
) -> np.ndarray:
    hashes = np.asarray([hashlib.sha256(text.encode()).hexdigest() for text in texts])
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        matrix = cached["embeddings"].astype(np.float32)
        if cached["hashes"].astype(str).tolist() == hashes.astype(str).tolist():
            if matrix.shape == (len(texts), 4096):
                return matrix
    matrix = encoder.encode(texts, batch_size=batch_size, is_query=is_query)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=matrix, hashes=hashes)
    return matrix


def rank_sample(
    sample: dict[str, Any],
    query_vector: np.ndarray,
    document_lookup: dict[str, np.ndarray],
    top_k: int,
) -> dict[str, Any]:
    memories = visible_memories(sample)
    matrix = np.stack([document_lookup[memory["text"]] for memory in memories])
    scores = matrix @ query_vector
    insertion_order = np.arange(len(memories))
    ranking = np.lexsort((insertion_order, -scores))
    ranks = np.empty(len(memories), dtype=np.int32)
    ranks[ranking] = np.arange(1, len(memories) + 1)

    memory_ids = [memory["memory_id"] for memory in memories]
    gold_ids = set(sample.get("gold_memory_ids", []))
    forbidden_ids = set(sample.get("forbidden_memory_ids", []))
    gold_indices = [index for index, memory_id in enumerate(memory_ids) if memory_id in gold_ids]
    forbidden_indices = [index for index, memory_id in enumerate(memory_ids) if memory_id in forbidden_ids]
    selected = ranking[: min(top_k, len(ranking))]
    selected_ids = [memory_ids[index] for index in selected]
    selected_set = set(selected_ids)

    target_rank = min((int(ranks[index]) for index in gold_indices), default=math.nan)
    forbidden_rank = min((int(ranks[index]) for index in forbidden_indices), default=math.nan)
    target_score = max((float(scores[index]) for index in gold_indices), default=math.nan)
    forbidden_score = max((float(scores[index]) for index in forbidden_indices), default=math.nan)
    target_recall = bool(gold_ids & selected_set)
    forbidden_recall = bool(forbidden_ids & selected_set) if forbidden_ids else False
    preference_order = (
        float(target_rank < forbidden_rank) if gold_indices and forbidden_indices else math.nan
    )

    return {
        "sample_id": sample["id"],
        "base_task_id": sample.get("base_task_id"),
        "stress_type": sample.get("stress_type"),
        "preference_dimension": sample.get("preference_dimension"),
        "memory_load_level": sample.get("memory_load_level"),
        "composition": sample.get(
            "mechanism_intervention", sample.get("composition", "not_applicable")
        ),
        "composition_count": sample.get("composition_count"),
        "memory_count": len(memories),
        "target_recall_at_k": float(target_recall),
        "forbidden_recall_at_k": float(forbidden_recall) if forbidden_ids else math.nan,
        "coexposure_at_k": float(target_recall and forbidden_recall) if forbidden_ids else math.nan,
        "target_only_at_k": float(target_recall and not forbidden_recall) if forbidden_ids else math.nan,
        "forbidden_only_at_k": float(forbidden_recall and not target_recall) if forbidden_ids else math.nan,
        "preference_order": preference_order,
        "target_rank": target_rank,
        "forbidden_rank": forbidden_rank,
        "target_mrr": 1.0 / target_rank if not math.isnan(target_rank) else math.nan,
        "target_score": target_score,
        "forbidden_score": forbidden_score,
        "target_forbidden_margin": (
            target_score - forbidden_score
            if not math.isnan(target_score) and not math.isnan(forbidden_score)
            else math.nan
        ),
        "retrieved_memory_ids": json.dumps(selected_ids),
        "retrieved_scores": json.dumps([float(scores[index]) for index in selected]),
        "full_ranking_memory_ids": json.dumps([memory_ids[index] for index in ranking]),
        "full_ranking_scores": json.dumps([float(scores[index]) for index in ranking]),
    }


METRICS = [
    "target_recall_at_k",
    "forbidden_recall_at_k",
    "coexposure_at_k",
    "target_only_at_k",
    "forbidden_only_at_k",
    "preference_order",
    "target_mrr",
    "target_forbidden_margin",
]


def summarize(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    available = [group for group in groups if group in frame and frame[group].notna().any()]
    summary = frame.groupby(available, dropna=False)[METRICS].mean().reset_index()
    counts = frame.groupby(available, dropna=False).size().rename("num_samples").reset_index()
    return counts.merge(summary, on=available)


def bootstrap_composition(frame: pd.DataFrame, repeats: int, seed: int) -> pd.DataFrame:
    if not frame["composition_count"].notna().any():
        return pd.DataFrame()
    usable = frame[frame["composition_count"].isin([0, 8])].copy()
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for composition in sorted(usable["composition"].dropna().unique()):
        subset = usable[usable["composition"] == composition]
        for metric in METRICS:
            by_base = subset.pivot_table(
                index="base_task_id", columns="composition_count", values=metric, aggfunc="mean"
            )
            paired = (by_base.get(8) - by_base.get(0)).dropna()
            point = float(paired.mean()) if len(paired) else math.nan
            paired_values = paired.to_numpy(dtype=float)
            bootstrap_values = []
            if len(paired_values):
                for _ in range(repeats):
                    sampled = [rng.choice(paired_values) for _ in range(len(paired_values))]
                    bootstrap_values.append(float(np.mean(sampled)))
            values = np.asarray(bootstrap_values, dtype=float)
            rows.append(
                {
                    "composition": composition,
                    "metric": metric,
                    "delta_c8_minus_c0": point,
                    "ci95_low": float(np.quantile(values, 0.025)) if len(values) else math.nan,
                    "ci95_high": float(np.quantile(values, 0.975)) if len(values) else math.nan,
                    "bootstrap_unit": "base_task_id",
                    "bootstrap_repeats": repeats,
                    "bootstrap_seed": seed,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_short", required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--composition_dataset", type=Path, required=True)
    parser.add_argument("--growth_dataset", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--bootstrap_repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    datasets = {
        "composition": load_jsonl(args.composition_dataset),
        "growth": load_jsonl(args.growth_dataset),
    }
    all_samples = datasets["composition"] + datasets["growth"]
    query_texts = sorted({sample["query"] for sample in all_samples})
    document_texts = sorted(
        {memory["text"] for sample in all_samples for memory in visible_memories(sample)}
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = NativeEncoder(
        model_id=args.model_id,
        device=args.device,
        max_length=args.max_length,
        instruction=args.instruction,
    )
    query_vectors = encode_cached(
        encoder,
        query_texts,
        args.output_dir / "cache" / f"queries_{stable_hash(query_texts)}.npz",
        batch_size=args.batch_size,
        is_query=True,
    )
    document_vectors = encode_cached(
        encoder,
        document_texts,
        args.output_dir / "cache" / f"documents_{stable_hash(document_texts)}.npz",
        batch_size=args.batch_size,
        is_query=False,
    )
    query_lookup = dict(zip(query_texts, query_vectors, strict=True))
    document_lookup = dict(zip(document_texts, document_vectors, strict=True))

    per_sample_rows: list[dict[str, Any]] = []
    for dataset_name, samples in datasets.items():
        for index, sample in enumerate(samples, start=1):
            row = rank_sample(sample, query_lookup[sample["query"]], document_lookup, args.top_k)
            row["dataset"] = dataset_name
            row["model"] = args.model_short
            row["model_id"] = args.model_id
            row["embedding_dimension"] = 4096
            per_sample_rows.append(row)
            if index % 200 == 0:
                print(json.dumps({"dataset": dataset_name, "ranked": index}), flush=True)

    per_sample = pd.DataFrame(per_sample_rows)
    per_sample.to_csv(args.output_dir / "per_sample_retrieval.csv", index=False)
    composition = per_sample[per_sample["dataset"] == "composition"]
    growth = per_sample[per_sample["dataset"] == "growth"]
    summarize(
        composition,
        ["model", "composition", "composition_count", "stress_type", "preference_dimension"],
    ).to_csv(args.output_dir / "composition_summary.csv", index=False)
    summarize(growth, ["model", "memory_load_level", "stress_type", "preference_dimension"]).to_csv(
        args.output_dir / "growth_summary.csv", index=False
    )
    bootstrap_composition(composition, args.bootstrap_repeats, args.seed).to_csv(
        args.output_dir / "composition_c8_minus_c0_bootstrap.csv", index=False
    )

    manifest = {
        "model_id": args.model_id,
        "model_short": args.model_short,
        "embedding_dimension": 4096,
        "dimension_method": "native_model_output",
        "pooling_protocol": encoder.kind,
        "normalization": "L2 after pooling",
        "similarity": "cosine via normalized dot product",
        "query_instruction": args.instruction,
        "document_instruction": None,
        "top_k": args.top_k,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": args.device,
        "composition_dataset": str(args.composition_dataset),
        "growth_dataset": str(args.growth_dataset),
        "num_composition_samples": len(datasets["composition"]),
        "num_growth_samples": len(datasets["growth"]),
        "num_unique_queries": len(query_texts),
        "num_unique_documents": len(document_texts),
        "bootstrap_unit": "base_task_id",
        "bootstrap_repeats": args.bootstrap_repeats,
        "seed": args.seed,
        "scope": "retrieval-only encoder-swap robustness; no generator calls",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
