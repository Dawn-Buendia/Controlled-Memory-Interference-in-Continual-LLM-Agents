"""Minimal local embedding adapter used by the public CMI runners."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np


class EmbeddingBackend:
    """Encode text with one local Hugging Face checkpoint."""

    def __init__(
        self,
        model_name: str,
        backend: str = "transformers",
        device: str | None = None,
        normalize: bool = True,
        output_dimension: int | None = None,
    ) -> None:
        if backend != "transformers":
            raise ValueError("The public adapter supports only the transformers backend")
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.output_dimension = output_dimension

    def embed(self, texts: str | Sequence[str]) -> list[list[float]]:
        import torch

        if isinstance(texts, str):
            texts = [texts]
        values = [str(text) for text in texts if str(text).strip()]
        if not values:
            return []

        tokenizer, model = self._load(self.model_name)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        batch = tokenizer(
            values,
            max_length=2048,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"][..., None].bool()
            pooled = hidden.masked_fill(~mask, 0.0).sum(dim=1)
            pooled /= batch["attention_mask"].sum(dim=1)[..., None]

        matrix = pooled.float().cpu().numpy().astype(np.float32)
        if self.output_dimension is not None:
            if self.output_dimension > matrix.shape[1]:
                raise ValueError(
                    f"Requested {self.output_dimension} dimensions from {matrix.shape[1]}-d output"
                )
            matrix = matrix[:, : self.output_dimension]
        if self.normalize:
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix.tolist()

    @staticmethod
    @lru_cache(maxsize=4)
    def _load(model_name: str):
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left",
        )
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        model.eval()
        return tokenizer, model
