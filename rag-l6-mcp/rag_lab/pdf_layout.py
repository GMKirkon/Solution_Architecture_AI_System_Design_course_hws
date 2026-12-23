"""Extract positioned text from PDF pages with pdfplumber."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import re
from statistics import median

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.utils import get_bbox_overlap
from pdfplumber.utils.exceptions import MalformedPDFException, PdfminerException


_HEADING = re.compile(r"^(?P<number>[0-9]+(?:\.[0-9]+){0,4})(?P<dot>\.?)\s+\S.*$")
_CHAPTER = re.compile(r"^(?:Лекция|Глава|Lecture|Chapter)\s+(?:[#№]\s*)?[0-9]+\s*[.:—-]\s*\S", re.IGNORECASE)
_DOT_LEADER = re.compile(r"(?:[.·]\s*){3,}|…")
_PAGE_NUMBER = re.compile(r"[0-9]+(?:\s*/\s*[0-9]+)?")
_BOLD_FONT = re.compile(r"bold|semibold|(?:cm|lm)[a-z]*bx", re.IGNORECASE)


@dataclass(frozen=True)
class PdfBlock:
    text: str
    heading_level: int | None = None


@dataclass(frozen=True)
class PdfPage:
    number: int
    blocks: tuple[PdfBlock, ...]


@dataclass(frozen=True)
class _Line:
    text: str
    left: float
    top: float
    bottom: float
    size: float
    bold: bool
    margin: tuple[str, str, float] | None


def _read_lines(page: Page) -> list[_Line]:
    bounds = get_bbox_overlap(page.bbox, page.cropbox)
    if bounds is None:
        return []
    visible = page.within_bbox(bounds)
    margin_height = visible.height * 0.08
    lines = []
    for raw in visible.extract_text_lines(return_chars=True, x_tolerance_ratio=0.2):
        text = raw["text"].replace("\u00ad", "").strip()
        chars = [char for char in raw["chars"] if char["text"].strip()]
        if not text or not chars:
            continue
        size = float(median(char["size"] for char in chars))
        bold_count = sum(_BOLD_FONT.search(char["fontname"]) is not None for char in chars)
        if raw["top"] < bounds[1] + margin_height:
            zone = "top"
        elif raw["bottom"] > bounds[3] - margin_height:
            zone = "bottom"
        else:
            zone = None
        margin = None
        if zone is not None:
            if _PAGE_NUMBER.fullmatch(text):
                continue
            margin = (zone, re.sub(r"[0-9]+", "#", text.casefold()), round(size, 1))
        lines.append(_Line(
            text, raw["x0"], raw["top"], raw["bottom"], size, 2 * bold_count >= len(chars), margin,
        ))
    return lines


def _heading_level(line: _Line, body_size: float) -> int | None:
    if len(line.text) > 160 or _DOT_LEADER.search(line.text):
        return None
    if not line.bold and line.size < body_size * 1.15:
        return None
    if _CHAPTER.match(line.text) and (line.margin is None or line.margin[0] == "top"):
        return 1
    match = _HEADING.fullmatch(line.text)
    if not match:
        return None
    level = match["number"].count(".") + 1
    return level if level > 1 or match["dot"] else None


def _blocks(lines: list[_Line], body_size: float) -> tuple[PdfBlock, ...]:
    blocks = []
    paragraph: list[str] = []
    previous = None
    for line in lines:
        level = _heading_level(line, body_size)
        paragraph_break = previous is not None and (
            line.top - previous.bottom > body_size * 0.6
            or line.left - previous.left > body_size * 1.3
        )
        if paragraph and (level is not None or paragraph_break):
            blocks.append(PdfBlock("\n".join(paragraph)))
            paragraph.clear()
        if level is not None:
            blocks.append(PdfBlock(line.text, heading_level=level))
        else:
            paragraph.append(line.text)
        previous = line
    if paragraph:
        blocks.append(PdfBlock("\n".join(paragraph)))
    return tuple(blocks)


def extract_pdf(data: bytes, *, page_ranges: list[tuple[int, int]] | None = None) -> list[PdfPage]:
    layout = []
    margins: Counter[tuple[str, str, float]] = Counter()
    try:
        with pdfplumber.open(BytesIO(data), unicode_norm="NFC") as pdf:
            pages = pdf.pages
            if page_ranges:
                if any(last > len(pages) for _, last in page_ranges):
                    raise ValueError(f"PDF page range exceeds document ({len(pages)} pages)")
                pages = [page for page in pages
                         if any(first <= page.page_number <= last for first, last in page_ranges)]
            for page in pages:
                lines = _read_lines(page)
                layout.append((page.page_number, lines))
                margins.update({line.margin for line in lines if line.margin is not None})
                page.close()
    except (MalformedPDFException, PdfminerException) as exc:
        raise ValueError(f"Cannot read PDF text layer: {exc}") from exc

    body = [line.size for _, lines in layout for line in lines if line.margin is None and line.size > 0]
    body_size = median(body) if body else 10.0
    return [
        PdfPage(number, _blocks([
            line for line in lines
            if line.margin is None or margins[line.margin] < 3 or line.size > body_size * 1.15
        ], body_size))
        for number, lines in layout
    ]
