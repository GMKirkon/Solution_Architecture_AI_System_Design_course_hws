from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory


_PROJECT = Path(__file__).resolve().parents[1]
_MANIFESTS = _PROJECT / "scripts/corpora"
_MAX_BYTES = 16 * 1024 * 1024


def _verify(path: Path, entry: dict) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Source bytes differ from the pinned snapshot: {entry['url']}")


def prepare_sources(name: str, root: Path) -> Path:
    manifest = (_MANIFESTS / f"{name}.json").read_bytes()
    files = json.loads(manifest)["files"]
    output = root / name / "sources"
    manifest_path = output / "manifest.json"
    if output.exists():
        if manifest_path.read_bytes() != manifest:
            raise ValueError(f"Existing manifest differs from the pinned manifest: {manifest_path}")
        for entry in files:
            _verify(output / entry["path"], entry)
        return manifest_path

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sources-", dir=output.parent) as temp:
        staging = Path(temp) / "sources"
        (staging / "core").mkdir(parents=True)
        for entry in files:
            path = PurePosixPath(entry["path"])
            if len(path.parts) != 2 or path.parts[0] != "core" or path.suffix != ".html":
                raise ValueError(f"Unexpected HTML source path: {path}")
            destination = staging / path
            subprocess.run(
                [
                    "curl", "-q", "--fail", "--silent", "--show-error", "--location",
                    "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "3",
                    "--connect-timeout", "10", "--max-time", "50", "--max-filesize", str(_MAX_BYTES),
                    "--output", str(destination), "--", entry["url"],
                ],
                check=True,
            )
            _verify(destination, entry)
        (staging / "manifest.json").write_bytes(manifest)
        staging.rename(output)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and verify one pinned documentation corpus.")
    parser.add_argument("corpus", choices=sorted(path.stem for path in _MANIFESTS.glob("*.json")))
    parser.add_argument("--root", type=Path, default=_PROJECT / "artifacts/corpora")
    args = parser.parse_args()
    try:
        manifest_path = prepare_sources(args.corpus, args.root)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Sources: {exc}\n")
    print(manifest_path)


if __name__ == "__main__":
    main()
