"""Build and load immutable dense-retrieval snapshots."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .contracts import SearchView


class IndexEncoder(Protocol):
    identity: dict

    def offsets(self, text: str) -> list[tuple[int, int]]: ...

    def encode_passages(self, texts: list[str]) -> NDArray[np.float32]: ...


_MATRIX_BY_MODE = {
    "baseline": "flat",
    "structure": "section",
    "section_direct": "section",
}


def _json_bytes(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _indexed_corpus(corpus: dict) -> tuple[dict, dict, dict]:
    if corpus["format"] not in (1, 2):
        raise ValueError("Unsupported prepared corpus format")
    documents = {doc["id"]: doc for doc in corpus["documents"]}
    sections = {section["id"]: section for section in corpus["sections"]}
    if len(documents) != len(corpus["documents"]) or len(sections) != len(corpus["sections"]):
        raise ValueError("Duplicate document or section ID in prepared corpus")
    default_access = "public" if corpus["format"] == 1 else None
    if any(doc.get("access", default_access) not in ("public", "admin") for doc in documents.values()):
        raise ValueError("Missing or invalid document access in prepared corpus")
    if corpus["format"] == 1 and any(doc.get("access") == "admin" for doc in documents.values()):
        raise ValueError("Restricted documents require prepared corpus format 2")

    children = defaultdict(list)
    spans = defaultdict(list)
    for section in sections.values():
        document_id = section["document_id"]
        document = documents.get(document_id)
        if document is None:
            raise ValueError(f"Unknown document for section {section['id']}")
        parent_id = section["parent_id"]
        if parent_id is not None:
            parent = sections.get(parent_id)
            if parent is None or parent["document_id"] != document_id or parent is section:
                raise ValueError(f"Invalid parent for section {section['id']}")
            children[parent_id].append(section["id"])
        for block in section["blocks"]:
            start, end = block["start"], block["end"]
            if not 0 <= start < end <= len(document["text"]):
                raise ValueError(f"Invalid text span for section {section['id']}")
            spans[document_id].append((start, end))

    for document_id, ranges in spans.items():
        ranges.sort()
        if any(end > next_start for (_, end), (next_start, _) in zip(ranges, ranges[1:])):
            raise ValueError(f"Overlapping source spans in {document_id}")
    ordered_children = {
        parent: tuple(sorted(ids, key=lambda section_id: (sections[section_id]["ordinal"], section_id)))
        for parent, ids in children.items()
    }
    return documents, sections, ordered_children


def _token_windows(count: int, window: int, overlap: int):
    for start in range(0, count, window - overlap):
        end = min(start + window, count)
        yield start, end
        if end == count:
            break


def _token_owners(offsets: list[tuple[int, int]], blocks: list[tuple[dict, str]]) -> list[str | None]:
    owners = []
    first = 0
    for start, end in offsets:
        while first < len(blocks) and blocks[first][0]["end"] <= start:
            first += 1
        owner = None
        widest = 0
        for position in range(first, len(blocks)):
            block, section_id = blocks[position]
            if block["start"] >= end:
                break
            overlap = min(block["end"], end) - max(block["start"], start)
            if overlap > widest:
                owner, widest = section_id, overlap
        owners.append(owner)
    return owners


def _chunk_languages(ranges: list[list[int]], blocks: list[dict]) -> list[str]:
    overlaps = [
        set(block["languages"])
        for block in blocks
        if any(start < block["end"] and block["start"] < end for start, end in ranges)
    ]
    return sorted(set.intersection(*overlaps)) if overlaps else []


def _flattened_chunks(documents, sections, offsets_for, window, overlap):
    blocks_by_doc = defaultdict(list)
    for section in sections.values():
        for block in section["blocks"]:
            blocks_by_doc[section["document_id"]].append((block, section["id"]))
    for document_id, document in documents.items():
        blocks = sorted(blocks_by_doc[document_id], key=lambda item: item[0]["start"])
        source_blocks = [block for block, _ in blocks]
        text = document["text"]
        offsets = offsets_for(text)
        owners = _token_owners(offsets, blocks)
        for start, end in _token_windows(len(offsets), window, overlap):
            coverage = Counter(owner for owner in owners[start:end] if owner is not None)
            if not coverage:
                continue
            section_id = min(
                coverage,
                key=lambda owner: (-coverage[owner], sections[owner]["ordinal"], owner),
            )
            left, right = offsets[start][0], offsets[end - 1][1]
            ranges = [[left, right]]
            yield document_id, section_id, ranges, _chunk_languages(
                ranges, source_blocks
            ), text[left:right]


def _section_text(text: str, blocks: list[dict]) -> tuple[str, list[tuple[int, int, int]]]:
    """Map joined section text back to its original canonical document ranges."""
    spans = []
    for block in sorted(blocks, key=lambda block: block["start"]):
        start, end = block["start"], block["end"]
        if spans and not text[spans[-1][1]:start].strip():
            spans[-1][1] = end
        else:
            spans.append([start, end])

    parts, coordinates = [], []
    offset = 0
    for start, end in spans:
        parts.append(text[start:end])
        coordinates.append((offset, offset + end - start, start))
        offset += end - start + 2
    return "\n\n".join(parts), coordinates


def _structured_chunks(documents, sections, offsets_for, window, overlap):
    for section in sections.values():
        if not section["blocks"]:
            continue
        document_id = section["document_id"]
        text, coordinates = _section_text(documents[document_id]["text"], section["blocks"])
        offsets = offsets_for(text)
        for start, end in _token_windows(len(offsets), window, overlap):
            left, right = offsets[start][0], offsets[end - 1][1]
            ranges = [
                [origin + max(left, first) - first, origin + min(right, last) - first]
                for first, last, origin in coordinates
                if left < last and first < right
            ]
            if ranges:
                yield document_id, section["id"], ranges, _chunk_languages(
                    ranges, section["blocks"]
                ), text[left:right]


def _check_vectors(vectors: NDArray, rows: int, dimensions: int) -> None:
    if vectors.dtype != np.float32 or vectors.shape != (rows, dimensions):
        raise ValueError(f"Embedding matrix must have shape {(rows, dimensions)} and dtype float32")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(vectors)) or not np.allclose(norms, 1, atol=1e-5, rtol=0):
        raise ValueError("Passage embeddings must be finite unit vectors")


def _write_matrix(directory: Path, name: str, records, encoder: IndexEncoder) -> dict:
    directory.mkdir()
    chunks, texts = [], []
    for document_id, section_id, ranges, languages, text in records:
        chunks.append({
            "chunk_id": f"{name}:{len(chunks)}",
            "section_id": section_id,
            "document_id": document_id,
            "ranges": ranges,
            "languages": languages,
        })
        texts.append(text)
    if not chunks:
        raise ValueError(f"Empty {name} index")
    vectors = np.asarray(encoder.encode_passages(texts), dtype=np.float32)
    _check_vectors(vectors, len(chunks), encoder.identity["dimensions"])

    chunk_bytes = b"".join(_json_bytes(chunk) + b"\n" for chunk in chunks)
    stream = BytesIO()
    np.save(stream, vectors, allow_pickle=False)
    vector_bytes = stream.getvalue()
    (directory / "chunks.jsonl").write_bytes(chunk_bytes)
    (directory / "vectors.npy").write_bytes(vector_bytes)

    chunks_hash = _digest(chunk_bytes)
    vectors_hash = _digest(vector_bytes)
    return {
        "rows": len(chunks),
        "chunks_sha256": chunks_hash,
        "vectors_sha256": vectors_hash,
        "matrix_id": _digest(_json_bytes([chunks_hash, vectors_hash])),
    }


def build_index(
    corpus: dict, destination: Path, encoder: IndexEncoder, *, window: int = 256, overlap: int = 32
) -> str:
    if type(window) is not int or type(overlap) is not int or not 0 <= overlap < window:
        raise ValueError("Window must be positive and overlap must be smaller than window")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Snapshot path already exists: {destination}")
    documents, sections, _ = _indexed_corpus(corpus)
    corpus_bytes = _json_bytes(corpus)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        working = Path(temp) / "snapshot"
        working.mkdir()
        (working / "corpus.json").write_bytes(corpus_bytes)
        matrices = {}
        for name, make_chunks in (("flat", _flattened_chunks), ("section", _structured_chunks)):
            records = make_chunks(documents, sections, encoder.offsets, window, overlap)
            matrices[name] = _write_matrix(working / name, name, records, encoder)
        manifest = {
            "format": corpus["format"],
            "encoder": dict(encoder.identity),
            "corpus_sha256": _digest(corpus_bytes),
            "source_manifest_sha256": corpus["manifest_sha256"],
            "window": window,
            "overlap": overlap,
            "matrices": matrices,
        }
        snapshot_id = _digest(_json_bytes(manifest))
        manifest["snapshot_id"] = snapshot_id
        (working / "manifest.json").write_bytes(_json_bytes(manifest) + b"\n")
        working.rename(destination)
    return snapshot_id


def _read_checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if _digest(data) != expected:
        raise ValueError(f"Artifact hash mismatch: {path.name}")
    return data


def _public_corpus(corpus: dict, document_ids: set[str]) -> dict:
    sections = [section for section in corpus["sections"] if section["document_id"] in document_ids]
    section_ids = {section["id"] for section in sections}
    return {
        "format": corpus["format"],
        "manifest_sha256": corpus["manifest_sha256"],
        "documents": [doc for doc in corpus["documents"] if doc["id"] in document_ids],
        "sections": sections,
        "links": [
            link for link in corpus["links"]
            if link["source_section_id"] in section_ids and link["target_section_id"] in section_ids
        ],
        "verification_relations": [
            relation for relation in corpus.get("verification_relations", [])
            if relation["source_section_id"] in section_ids and relation["target_section_id"] in section_ids
        ],
        "diagnostics": [item for item in corpus.get("diagnostics", []) if item["path"] in document_ids],
    }


def load_index(path: Path, mode: str, encoder_identity: dict | None = None, *, role: str = "user") -> SearchView:
    if role not in ("user", "admin"):
        raise ValueError(f"Unsupported index role: {role}")
    matrix_name = _MATRIX_BY_MODE.get(mode)
    if matrix_name is None:
        raise ValueError(f"Unsupported search mode: {mode}")
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_bytes())
    snapshot_id = manifest.pop("snapshot_id", None)
    if manifest.get("format") not in (1, 2) or snapshot_id != _digest(_json_bytes(manifest)):
        raise ValueError("Invalid snapshot format or snapshot ID")
    snapshot_encoder = manifest["encoder"]
    if encoder_identity is not None and snapshot_encoder != encoder_identity:
        raise ValueError("Snapshot encoder identity does not match the query encoder")

    corpus = json.loads(_read_checked(path / "corpus.json", manifest["corpus_sha256"]))
    if corpus.get("format") != manifest["format"]:
        raise ValueError("Prepared corpus format does not match the index")
    if corpus["manifest_sha256"] != manifest["source_manifest_sha256"]:
        raise ValueError("Prepared corpus identity does not match the index")
    documents, sections, children = _indexed_corpus(corpus)

    metadata = manifest["matrices"][matrix_name]
    chunks_hash, vectors_hash = metadata["chunks_sha256"], metadata["vectors_sha256"]
    matrix_id = _digest(_json_bytes([chunks_hash, vectors_hash]))
    if matrix_id != metadata["matrix_id"]:
        raise ValueError("Invalid matrix ID")
    matrix_path = path / matrix_name
    chunk_bytes = _read_checked(matrix_path / "chunks.jsonl", chunks_hash)
    chunks = tuple(json.loads(line) for line in chunk_bytes.splitlines())
    if not chunks or len(chunks) != metadata["rows"]:
        raise ValueError("Chunk count does not match manifest")
    if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    for chunk in chunks:
        section = sections.get(chunk["section_id"])
        document_id = chunk["document_id"]
        if section is None or section["document_id"] != document_id:
            raise ValueError(f"Invalid section for chunk {chunk['chunk_id']}")
        text_length = len(documents[document_id]["text"])
        ranges = chunk["ranges"]
        if not ranges or any(not 0 <= start < end <= text_length for start, end in ranges):
            raise ValueError(f"Invalid range for chunk {chunk['chunk_id']}")

    vector_bytes = _read_checked(matrix_path / "vectors.npy", vectors_hash)
    vectors = np.load(BytesIO(vector_bytes), allow_pickle=False)
    if not isinstance(vectors, np.ndarray):
        raise ValueError("Expected a single embedding matrix")
    _check_vectors(vectors, len(chunks), snapshot_encoder["dimensions"])
    if role == "user":
        public_ids = {doc_id for doc_id, doc in documents.items() if doc.get("access", "public") == "public"}
        if len(public_ids) < len(documents):
            rows = [i for i, chunk in enumerate(chunks) if chunk["document_id"] in public_ids]
            chunks = tuple(chunks[i] for i in rows)
            vectors = vectors[rows]
            corpus = _public_corpus(corpus, public_ids)
            documents, sections, children = _indexed_corpus(corpus)
            matrix_id = _digest(_json_bytes([matrix_id, sorted(public_ids)]))
    vectors.flags.writeable = False
    return SearchView(
        corpus=corpus,
        chunks=chunks,
        vectors=vectors,
        matrix_id=matrix_id,
        snapshot_id=snapshot_id,
        mode=mode,
        documents=documents,
        sections=sections,
        children=children,
    )
