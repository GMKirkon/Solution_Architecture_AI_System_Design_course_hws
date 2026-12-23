"""The pinned multilingual E5 encoder used by indexing and retrieval."""

from collections.abc import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from rag_lab.contracts import QueryLengthError

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MAX_TOKENS = 512


class E5Encoder:
    """Load one CPU encoder and apply the E5 input conventions."""

    def __init__(self) -> None:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=True
        )
        self.model = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True
        ).to("cpu").eval()
        self.identity = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "tokenizer_revision": MODEL_REVISION,
            "dimensions": self.model.config.hidden_size,
            "max_tokens": MAX_TOKENS,
            "normalization": "l2",
        }

    def offsets(self, text: str) -> list[tuple[int, int]]:
        tokens = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return tokens["offset_mapping"]

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_queries([query])[0]

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode(queries, "query: ")

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        return self._encode(passages, "passage: ")

    @torch.inference_mode()
    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.empty((0, self.identity["dimensions"]), dtype=np.float32)

        encodings = []
        for start in range(0, len(texts), 32):
            batch = [prefix + text for text in texts[start : start + 32]]
            tokens = self.tokenizer(batch, padding=True, return_tensors="pt", verbose=False)
            lengths = tokens["attention_mask"].sum(dim=1)
            if (lengths > MAX_TOKENS).any():
                first = int((lengths > MAX_TOKENS).nonzero()[0].item())
                length = int(lengths[first].item())
                raise QueryLengthError(f"E5 input {start + first} has {length} tokens, limit {MAX_TOKENS}")

            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).bool()
            pooled = hidden.masked_fill(~mask, 0).sum(dim=1) / lengths.unsqueeze(-1)
            encodings.append(torch.nn.functional.normalize(pooled, p=2, dim=1).numpy())
        return np.concatenate(encodings, axis=0)
