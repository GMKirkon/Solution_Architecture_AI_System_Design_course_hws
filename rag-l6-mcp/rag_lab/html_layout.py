from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import unquote

from bs4 import BeautifulSoup, Tag


_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_BLOCKS = (*_HEADINGS, "p", "pre", "li", "dt", "dd", "caption", "tr", "figcaption")
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


@dataclass(frozen=True)
class HtmlBlock:
    text: str
    level: int | None
    anchors: tuple[str, ...]
    links: tuple[str, ...]


def _anchor_ids(tag: Tag) -> Iterator[str]:
    for candidate in (tag, *tag.find_all(id=True), *tag.find_all("a", attrs={"name": True})):
        value = candidate.get("id") or candidate.get("name")
        if isinstance(value, str) and value:
            yield value


def _heading_anchors(heading: Tag) -> Iterator[str]:
    yield from _anchor_ids(heading)
    for before in heading.previous_siblings:
        if isinstance(before, Tag):
            if before.name not in ("a", "span") or before.get_text(strip=True):
                break
            yield from _anchor_ids(before)
    for parent in heading.parents:
        if parent.get("id") and parent.find(_HEADINGS) is heading:
            yield parent["id"]


def _content_anchors(tag: Tag) -> Iterator[str]:
    yield from _anchor_ids(tag)
    for parent in tag.parents:
        classes = parent.get("class", ())
        wrapper = parent.name in ("aside", "figure", "table") or "footnote" in classes or "imageblock" in classes
        if wrapper and parent.get("id") and parent.find(_BLOCKS) is tag:
            yield parent["id"]


def _block_text(tag: Tag) -> str:
    if tag.name == "pre":
        return f"```\n{tag.get_text().rstrip()}\n```"
    if tag.name == "tr":
        cells = tag.find_all(("th", "td"), recursive=False)
        return " | ".join(" ".join(cell.get_text(" ", strip=True).split()) for cell in cells)
    parts = []
    for string in tag.strings:
        owner = string.find_parent(_BLOCKS)
        if owner is tag:
            parts.append(string)
    return " ".join("".join(parts).split())


def extract_html(data: bytes, selector: str, heading_selector: str | None) -> Iterator[HtmlBlock]:
    soup = BeautifulSoup(data, "html.parser")
    content = soup.select(selector)
    if len(content) != 1:
        raise ValueError(f"Expected one HTML content region for {selector!r}, found {len(content)}")
    main = content[0]
    for tag in main.select("script, style, nav, noscript, template, .copybutton"):
        tag.decompose()
    for tag in main.select("sup"):
        if tag.string and tag.string.isdecimal():
            tag.string.replace_with(tag.string.translate(_SUPERSCRIPT))
    for tag in main.select("div.imageblock > .title, div.code-block-caption"):
        tag.name = "figcaption"

    heading_ids = {id(tag) for tag in main.select(heading_selector or ", ".join(_HEADINGS))}

    for tag in main.find_all(_BLOCKS):
        if tag.find_parent(("pre", "tr")) is not None:
            continue
        level = int(tag.name[1]) if tag.name in _HEADINGS and id(tag) in heading_ids else None
        anchors = []
        if level is not None or tag.name == "figcaption":
            for permalink in tag.select("a.headerlink[href^='#'], a.id_link[href^='#']"):
                anchors.append(unquote(permalink["href"][1:]))
                permalink.decompose()
        if level is not None:
            anchors.extend(_heading_anchors(tag))
        else:
            anchors.extend(_content_anchors(tag))
        text = _block_text(tag)
        if not text:
            continue
        links = tuple(
            link["href"] for link in tag.find_all("a", href=True)
            if link.find_parent(_BLOCKS) is tag or tag.name in ("pre", "tr")
        )
        yield HtmlBlock(text, level, tuple(dict.fromkeys(filter(None, anchors))), links)
