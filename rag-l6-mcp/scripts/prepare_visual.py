from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image
import pypdfium2 as pdfium


_PROJECT = Path(__file__).resolve().parents[1]
_MAX_BYTES = 16 * 1024 * 1024
_OUTPUT = _PROJECT / "artifacts/visual-sources"


def _verify(path: Path, expected_digest: str) -> str:
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError(f"Image source exceeds the size limit: {path.name}")
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_digest:
        raise ValueError(f"Image source checksum mismatch: {path.name}")
    return digest


def _download(url: str, destination: Path, expected_digest: str) -> None:
    subprocess.run(
        [
            "curl", "-q", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "3",
            "--connect-timeout", "10", "--max-time", "60", "--max-filesize",
            str(_MAX_BYTES), "--output", str(destination), "--", url,
        ],
        check=True,
    )
    _verify(destination, expected_digest)


def _cached_pdf(filename: str, source: dict, temporary: Path) -> Path:
    local = _PROJECT / "artifacts/pdf-downloads" / filename
    path = local if local.is_file() else temporary / filename
    if not path.is_file():
        _download(source.get("download_url", source["url"]), path, source["sha256"])
    else:
        _verify(path, source["sha256"])
    return path


def _render_pdf(entry: dict, source: dict, temporary: Path, destination: Path) -> dict:
    filename = entry["pdf"]
    if Path(filename).name != filename or not filename.endswith(".pdf"):
        raise ValueError(f"Invalid visual PDF filename: {filename}")
    path = _cached_pdf(filename, source, temporary)
    page_number = entry["page"]
    with pdfium.PdfDocument(path) as document:
        if type(page_number) is not int or not 1 <= page_number <= len(document):
            raise ValueError(f"Invalid visual PDF page: {page_number}")
        with closing(document[page_number - 1]) as page, closing(page.render(scale=2)) as bitmap:
            image = bitmap.to_pil().convert("RGB")
    if "crop" in entry:
        left, top, right, bottom = (coordinate * 2 for coordinate in entry["crop"])
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError(f"Visual PDF crop exceeds source page: {entry['id']}")
        image = image.crop((left, top, right, bottom))
    image.save(destination, format="PNG")
    return {
        "url": f"{source['url']}#page={page_number}",
        "author": source["author"],
        "license": "Publicly available PDF; reuse license not specified",
        "page": page_number,
    }


def prepare_visual(output: Path) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Visual sources output already exists: {output}")
    sources = json.loads((_PROJECT / "scripts/visual_sources.json").read_bytes())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        temporary = Path(temp)
        staging = temporary / "sources"
        (staging / "images").mkdir(parents=True)
        images = []
        ids = set()
        for entry in sources["images"]:
            image_id = entry["id"]
            if not image_id or not all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in image_id) or image_id in ids:
                raise ValueError(f"Invalid or duplicate visual ID: {image_id}")
            ids.add(image_id)
            relative = f"images/{image_id}.png"
            destination = staging / relative
            if "pdf" in entry:
                source_ref = _render_pdf(entry, sources["pdfs"][entry["pdf"]], temporary, destination)
            else:
                _download(entry["download_url"], destination, entry["sha256"])
                source_ref = entry["source_ref"]
            with Image.open(destination) as image:
                if image.format != "PNG":
                    raise ValueError(f"Expected a PNG source: {image_id}")
                image.verify()
            images.append({
                "id": image_id,
                "path": relative,
                "sha256": sha256(destination.read_bytes()).hexdigest(),
                "title": entry["title"],
                "access": "public",
                "source_ref": source_ref,
            })
        (staging / "manifest.json").write_text(
            json.dumps({"format": 1, "images": images}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Visual sources output already exists: {output}")
        staging.rename(output)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pinned public visual sources.")
    parser.add_argument("--out", type=Path, default=_OUTPUT)
    args = parser.parse_args()
    try:
        manifest = prepare_visual(args.out)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Visual source preparation failed: {exc}\n")
    print(manifest)


if __name__ == "__main__":
    main()
