"""Assemble the pinned Markdown and PDF inputs for a local study corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory


_PROJECT = Path(__file__).resolve().parents[1]
_MAX_PDF_BYTES = 32 * 1024 * 1024


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or path.as_posix() != name or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe corpus path: {name}")
    return path


def _local_file(root: Path, relative: PurePosixPath) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Expected a local corpus file inside {root}: {relative}")
    return path


def _copy_pdf(entry: dict, relative: PurePosixPath, destination: Path) -> None:
    if len(relative.parts) != 3 or relative.parts[:2] != ("core", "lectures") or relative.suffix != ".pdf":
        raise ValueError(f"Unexpected lecture PDF path: {relative}")
    cache = _PROJECT / "artifacts/pdf-downloads"
    cached = cache / relative.name
    if cached.exists() or cached.is_symlink():
        cached = _local_file(cache, PurePosixPath(relative.name))
        if cached.stat().st_size > _MAX_PDF_BYTES:
            raise ValueError(f"PDF exceeds the size limit: {relative}")
        shutil.copyfile(cached, destination)
    else:
        subprocess.run(
            [
                "curl", "-q", "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "3",
                "--connect-timeout", "10", "--max-time", "60", "--max-filesize",
                str(_MAX_PDF_BYTES), "--output", str(destination), "--",
                entry.get("download_url", entry["url"]),
            ],
            check=True,
        )


def prepare_study(output: Path) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Study corpus output already exists: {output}")

    entries = []
    references = []
    for manifest_path in (_PROJECT.parent / "rag-l6-corpus/manifest.json", _PROJECT / "practice/manifest.json"):
        manifest = json.loads(manifest_path.read_bytes())
        entries.extend((manifest_path.parent, entry) for entry in manifest["files"])
        references.extend(manifest.get("references", ()))
    lectures = json.loads((_PROJECT / "scripts/study_pdfs.json").read_bytes())
    entries.extend((None, entry) for entry in lectures)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp) / "sources"
        staging.mkdir(mode=0o700)
        files = []
        seen = set()
        for source_root, entry in entries:
            relative = _relative(entry["path"])
            if relative in seen or relative == PurePosixPath("manifest.json"):
                raise ValueError(f"Unexpected or duplicate corpus path: {relative}")
            seen.add(relative)
            file = dict(entry)
            if file["role"] == "document":
                file.setdefault("access", "public")
            files.append(file)

            origin = None
            if source_root is not None:
                try:
                    origin = _local_file(source_root, relative)
                except FileNotFoundError:
                    if (
                        relative.parts[:2] == ("parallel", "dijkstra-translations")
                        and entry.get("source") == "dijkstra-translations"
                        and entry["role"] in {"document", "license"}
                    ):
                        continue
                    raise

            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if origin is None:
                _copy_pdf(entry, relative, destination)
            else:
                shutil.copyfile(origin, destination)

            data = destination.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Corpus checksum mismatch: {relative}")
            if origin is None and not data.startswith(b"%PDF-"):
                raise ValueError(f"Expected PDF bytes: {relative}")

        manifest = {"format": 2, "topic": "Алгоритмы и структуры данных", "files": files, "references": references}
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Study corpus output already exists: {output}")
        staging.rename(output)

    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=_PROJECT / "artifacts/study-sources")
    args = parser.parse_args()
    try:
        manifest = prepare_study(args.out)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Study corpus preparation failed: {exc}\n")
    print(manifest)


if __name__ == "__main__":
    main()
