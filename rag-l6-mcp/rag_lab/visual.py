from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import NotRequired, Protocol, TypedDict
from urllib.parse import urlsplit

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from .contracts import QueryLengthError
from .index import _check_vectors, _digest, _json_bytes

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MAX_TOKENS = 64
MAX_K = 10
_IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_PIXELS = 16_000_000
_BATCH_SIZE = 8


class VisualSourceRef(TypedDict):
    url: str
    author: str
    license: str
    license_url: NotRequired[str]
    page: NotRequired[int]


class VisualHit(TypedDict):
    id: str
    title: str
    score: float
    source_ref: VisualSourceRef
    image_path: str


class VisualSearchResult(TypedDict):
    snapshot_id: str
    hits: list[VisualHit]


class VisualEncoder(Protocol):
    identity: dict

    def encode_images(self, images: list[Image.Image]) -> NDArray[np.float32]: ...


class SiglipEncoder:
    def __init__(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.model = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True,
        ).to("cpu").eval()
        self.image_processor = AutoImageProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=True,
        )
        self.identity = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dimensions": self.model.config.vision_config.hidden_size,
            "max_tokens": MAX_TOKENS,
            "normalization": "l2",
        }

    def encode_images(self, images: list[Image.Image]) -> NDArray[np.float32]:
        import torch

        inputs = self.image_processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            features = self.model.get_image_features(**inputs)
            return torch.nn.functional.normalize(features.float(), dim=1).numpy()

    def encode_query(self, query: str) -> NDArray[np.float32]:
        import torch

        tokens = self.tokenizer(
            query, max_length=MAX_TOKENS, padding="max_length", truncation=False,
            return_tensors="pt", verbose=False,
        )
        if tokens.input_ids.shape[1] > MAX_TOKENS:
            raise QueryLengthError(f"Visual query exceeds the SigLIP token limit ({MAX_TOKENS})")
        with torch.inference_mode():
            features = self.model.get_text_features(**tokens)
            return torch.nn.functional.normalize(features.float(), dim=1).numpy()[0]


@dataclass(frozen=True)
class VisualIndex:
    path: Path
    snapshot_id: str
    images: tuple[dict, ...]
    vectors: NDArray[np.float32]


def _relative_image_path(name: str) -> PurePosixPath:
    relative = PurePosixPath(name)
    if (
        relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] != "images"
        or ".." in relative.parts or "\\" in name or relative.as_posix() != name
        or relative.suffix.lower() not in _IMAGE_FORMATS
    ):
        raise ValueError(f"Expected a relative PNG/JPEG path under images/: {name}")
    return relative


def _validate_images(images: list[dict]) -> None:
    if not isinstance(images, list) or not images:
        raise ValueError("The visual manifest must contain images")
    ids, paths = set(), set()
    for image in images:
        if not isinstance(image, dict) or image.get("access") != "public":
            raise ValueError("Visual retrieval requires explicitly public images")
        for key in ("id", "path", "sha256", "title"):
            if not isinstance(image.get(key), str) or not image[key].strip():
                raise ValueError(f"Invalid visual image metadata: {key}")
        relative = _relative_image_path(image["path"])
        if image["id"] in ids or relative in paths:
            raise ValueError(f"Duplicate visual image ID or path: {image['id']}")
        ids.add(image["id"])
        paths.add(relative)

        source = image.get("source_ref")
        if not isinstance(source, dict) or any(
            not isinstance(source.get(key), str) or not source[key].strip()
            for key in ("url", "author", "license")
        ):
            raise ValueError(f"Visual image requires URL, author and license: {image['id']}")
        link = urlsplit(source["url"])
        if link.scheme != "https" or not link.hostname or link.username is not None:
            raise ValueError(f"Visual image requires a public HTTPS source: {image['id']}")
        if "page" in source and (type(source["page"]) is not int or source["page"] < 1):
            raise ValueError(f"Invalid visual source page: {image['id']}")


def _read_image_bytes(root: Path, image: dict) -> bytes:
    relative = _relative_image_path(image["path"])
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Image path is outside the visual input: {relative}")
    with path.open("rb") as file:
        data = file.read(_MAX_IMAGE_BYTES + 1)
    if len(data) > _MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds the file size limit: {relative}")
    if _digest(data) != image["sha256"]:
        raise ValueError(f"Image hash mismatch: {relative}")
    return data


def _decode_image(data: bytes, name: str) -> Image.Image:
    expected_format = _IMAGE_FORMATS[Path(name).suffix.lower()]
    try:
        with Image.open(BytesIO(data), formats=[expected_format]) as image:
            if image.width * image.height > _MAX_IMAGE_PIXELS or image.n_frames != 1:
                raise ValueError(f"Expected a static image within the pixel limit: {name}")
            oriented = ImageOps.exif_transpose(image)
            rgba = oriented.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid {expected_format} image: {name}") from exc


def build_visual_index(manifest_path: Path, destination: Path, encoder: VisualEncoder) -> str:
    manifest_path = Path(manifest_path).resolve()
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Visual snapshot already exists: {destination}")

    input_bytes = manifest_path.read_bytes()
    source = json.loads(input_bytes)
    if not isinstance(source, dict) or type(source.get("format")) is not int or source["format"] != 1:
        raise ValueError("Invalid visual input manifest format")
    images = source.get("images")
    _validate_images(images)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "snapshot"
        staging.mkdir()
        batches = []
        indexed_images = []
        for start in range(0, len(images), _BATCH_SIZE):
            decoded = []
            for image in images[start : start + _BATCH_SIZE]:
                data = _read_image_bytes(manifest_path.parent, image)
                pixels = _decode_image(data, image["path"])
                copied = staging / image["path"]
                copied.parent.mkdir(parents=True, exist_ok=True)
                image_format = _IMAGE_FORMATS[copied.suffix.lower()]
                pixels.save(copied, format=image_format)
                if copied.stat().st_size > _MAX_IMAGE_BYTES:
                    raise ValueError(f"Normalized image exceeds the file size limit: {image['path']}")
                normalized = copied.read_bytes()
                indexed_images.append({**image, "source_sha256": image["sha256"], "sha256": _digest(normalized)})
                decoded.append(pixels if image_format == "PNG" else _decode_image(normalized, image["path"]))
            vectors = np.asarray(encoder.encode_images(decoded), dtype=np.float32)
            _check_vectors(vectors, len(decoded), encoder.identity["dimensions"])
            batches.append(vectors)

        stream = BytesIO()
        np.save(stream, np.concatenate(batches, axis=0), allow_pickle=False)
        vector_bytes = stream.getvalue()
        manifest = {
            "format": 1,
            "kind": "visual",
            "encoder": dict(encoder.identity),
            "source_manifest_sha256": _digest(input_bytes),
            "vectors_sha256": _digest(vector_bytes),
            "images": indexed_images,
        }
        snapshot_id = _digest(_json_bytes(manifest))
        manifest["snapshot_id"] = snapshot_id
        (staging / "vectors.npy").write_bytes(vector_bytes)
        (staging / "manifest.json").write_bytes(_json_bytes(manifest) + b"\n")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Visual snapshot already exists: {destination}")
        staging.rename(destination)
    return snapshot_id


def load_visual_index(path: Path, encoder_identity: dict) -> VisualIndex:
    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("Expected a visual snapshot manifest")
    snapshot_id = manifest.pop("snapshot_id", None)
    if (
        manifest.get("kind") != "visual" or manifest.get("format") != 1
        or snapshot_id != _digest(_json_bytes(manifest))
    ):
        raise ValueError("Invalid visual snapshot format or ID")
    if manifest.get("encoder") != encoder_identity:
        raise ValueError("Visual snapshot encoder identity does not match the query encoder")

    images = manifest.get("images")
    _validate_images(images)
    for image in images:
        if not isinstance(image.get("source_sha256"), str) or len(image["source_sha256"]) != 64:
            raise ValueError("Rebuild the visual snapshot to normalize its images")
        _decode_image(_read_image_bytes(path, image), image["path"])
    vector_bytes = (path / "vectors.npy").read_bytes()
    if _digest(vector_bytes) != manifest.get("vectors_sha256"):
        raise ValueError("Visual embeddings hash mismatch")
    vectors = np.load(BytesIO(vector_bytes), allow_pickle=False)
    if not isinstance(vectors, np.ndarray):
        raise ValueError("Expected one visual embedding matrix")
    _check_vectors(vectors, len(images), encoder_identity["dimensions"])
    vectors.flags.writeable = False
    return VisualIndex(path, snapshot_id, tuple(images), vectors)


def read_visual_image(index: VisualIndex, image_path: str) -> bytes:
    image = next((row for row in index.images if row["path"] == image_path), None)
    if image is None:
        raise ValueError("Image path does not belong to this visual snapshot")
    return _read_image_bytes(index.path, image)


def search_images(
    index: VisualIndex, encode_query: Callable[[str], NDArray[np.float32]], query: str, k: int,
) -> VisualSearchResult:
    if not query.strip():
        raise ValueError("A visual query cannot be blank")
    if type(k) is not int or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer from 1 to {MAX_K}")

    query_vector = np.asarray(encode_query(query.strip()), dtype=np.float32)
    _check_vectors(query_vector[None], 1, index.vectors.shape[1])
    scores = np.clip(index.vectors @ query_vector, -1.0, 1.0)
    hits: list[VisualHit] = []
    for row in np.argsort(-scores, kind="stable")[:k]:
        image = index.images[row]
        hits.append({
            "id": image["id"],
            "title": image["title"],
            "score": float(scores[row]),
            "source_ref": dict(image["source_ref"]),
            "image_path": image["path"],
        })
    return {"snapshot_id": index.snapshot_id, "hits": hits}
