"""Score retrieved sections with a pinned multilingual cross-encoder."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rag_lab.contracts import SectionHit


MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
MAX_TOKENS = 256
_BATCH_SIZE = 12
_EXCERPT_CHARACTERS = 900
_TITLE_CHARACTERS = 240


def _passage(hit: SectionHit) -> str:
    sources: dict[str, list[str]] = {}
    for fragment in hit["fragments"]:
        sources.setdefault(fragment["source_section_id"], []).append(fragment["text"])

    per_source = _EXCERPT_CHARACTERS // max(1, len(sources))
    parts = [" > ".join(hit["title_path"])[:_TITLE_CHARACTERS]]
    for snippets in sources.values():
        parts.append("\n".join(snippets)[:per_source])
    return "\n\n".join(parts)


class CrossEncoderReranker:
    def __init__(self) -> None:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True,
        ).to("cpu").eval()
        self.identity = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "max_tokens": MAX_TOKENS,
        }

    @torch.inference_mode()
    def __call__(self, query: str, hits: list[SectionHit]) -> list[float]:
        scores = []
        for start in range(0, len(hits), _BATCH_SIZE):
            passages = [_passage(hit) for hit in hits[start : start + _BATCH_SIZE]]
            inputs = self.tokenizer(
                [query] * len(passages), passages, padding=True, truncation=True,
                max_length=MAX_TOKENS, return_tensors="pt",
            )
            scores.extend(self.model(**inputs).logits.reshape(-1).tolist())
        return scores
