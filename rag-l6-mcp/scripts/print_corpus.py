"""Print the indexed text on A4 to document the size of the L6 corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 42
BODY_SIZE = 9.5
LEADING = 13.5
FONT = "CorpusUnicode"
DEFAULT_FONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
INK = colors.HexColor("#171E26")
MUTED = colors.HexColor("#4C5B68")
LINK = colors.HexColor("#215D82")


@lru_cache(maxsize=8192)
def glyph_width(character: str, size: float) -> float:
    return pdfmetrics.stringWidth(character, FONT, size)


def wrap(line: str, size: float):
    """Wrap using the actual embedded font width and preserve indentation."""
    line = line.expandtabs(4)
    if not line:
        yield ""
        return
    limit = PAGE_WIDTH - 2 * MARGIN
    while line:
        width = 0.0
        boundary = 0
        end = len(line)
        for index, character in enumerate(line):
            width += glyph_width(character, size)
            if width > limit:
                end = boundary or index
                break
            if character.isspace():
                boundary = index + 1
        yield line[:end]
        line = line[end:]


def print_corpus(corpus: dict, manifest: dict, pdf: Canvas) -> int:
    entries = {item["path"]: item for item in manifest["files"]}
    coordinates: dict[str, list[int]] = {}
    for section in corpus["sections"]:
        lines = coordinates.setdefault(section["document_id"], [])
        for block in section["blocks"]:
            lines.extend((block["line_start"], block["line_end"]))

    top = PAGE_HEIGHT - 65
    bottom = 54
    y = top
    pages = 0

    def close_page() -> None:
        nonlocal pages, y
        pages += 1
        pdf.setStrokeColor(colors.HexColor("#D4DDE2"))
        pdf.line(MARGIN, 44, PAGE_WIDTH - MARGIN, 44)
        pdf.setFillColor(MUTED)
        pdf.setFont(FONT, 8)
        pdf.drawString(MARGIN, PAGE_HEIGHT - 38, "L6 / Печатный срез канонического корпуса")
        pdf.drawString(MARGIN, 29, f"Манифест {corpus['manifest_sha256'][:16]}…")
        pdf.drawRightString(PAGE_WIDTH - MARGIN, 29, str(pages))
        pdf.showPage()
        y = top

    def draw(row: str, size: float, color, url: str | None = None) -> None:
        nonlocal y
        if y < bottom:
            close_page()
        pdf.setFillColor(color)
        pdf.setFont(FONT, size)
        pdf.drawString(MARGIN, y, row)
        if url and row.strip():
            width = pdfmetrics.stringWidth(row, FONT, size)
            pdf.linkURL(url, (MARGIN, y - 2, MARGIN + width, y + size), relative=0)
        y -= LEADING

    for number, document in enumerate(corpus["documents"], 1):
        source_lines = coordinates[document["id"]]
        license_name = entries[document["path"]].get("license") or "Учебная заметка"
        header = [
            (f"{number:02d}. {document['title']}", 12.0, INK, None),
            (document["path"], 8.5, MUTED, None),
            (f"Диапазон строк исходника {min(source_lines)}-{max(source_lines)} · {license_name}",
             8.5, MUTED, None),
        ]
        for url in ([document["url"]] if document.get("url") else []) + document["references"]:
            header.append((url, 8.0, LINK, url))
        rows = [(row, size, color, url) for line, size, color, url in header for row in wrap(line, size)]
        if y - (len(rows) + 2) * LEADING < bottom and y < top:
            close_page()
        for row, size, color, url in rows:
            draw(row, size, color, url)
        y -= LEADING / 2
        for line in document["text"].split("\n"):
            for row in wrap(line, BODY_SIZE):
                draw(row, BODY_SIZE, INK)
        y -= LEADING

    close_page()
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/corpus.json"))
    parser.add_argument("--manifest", type=Path, default=Path("../rag-l6-corpus/manifest.json"))
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    parser.add_argument("--out", type=Path, default=Path("results/l6/corpus-print.pdf"))
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_bytes())
    manifest_bytes = args.manifest.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != corpus["manifest_sha256"]:
        parser.error("manifest SHA-256 does not match the prepared corpus")
    font = TTFont(FONT, str(args.font))
    missing = {
        char for doc in corpus["documents"] for char in doc["text"]
        if not char.isspace() and ord(char) not in font.face.charWidths
    }
    if missing:
        parser.error("font lacks corpus glyphs: " + "".join(sorted(missing)))
    pdfmetrics.registerFont(font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temporary:
        temporary_path = Path(temporary) / args.out.name
        pdf = Canvas(str(temporary_path), pagesize=A4, invariant=True, pageCompression=True)
        pdf.setTitle("L6 - печатный срез канонического корпуса")
        count = print_corpus(corpus, json.loads(manifest_bytes), pdf)
        pdf.save()
        # Copy into place only after ReportLab successfully closes the document.
        temporary_path.replace(args.out)
    print(json.dumps({"pdf": str(args.out), "pages": count, "documents": len(corpus["documents"])}))


if __name__ == "__main__":
    main()
