"""Import the fixed L6 corpus without executing Markdown, MDX, or templates."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import tomllib
import unicodedata
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urljoin, urlsplit


_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
_FENCE = re.compile(r"^\s*([`]{3,}|~{3,})(.*)$")
_TAG = re.compile(r"^\s*</?([A-Z][\w.]*|video|source|img|br)\b")
_ATTR = re.compile(r"""([\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_INLINE_LINK = re.compile(
    r"""(!?)\[([^]\n]*)\]\((<[^>\n]+>|(?:[^()\s]|\([^()\n]*\))+)(?:\s+(?:"[^"]*"|'[^']*'))?\)"""
)
_LANGUAGE = re.compile(r"^@\{lang\.(en|ja|end)\}$")
_KEYWORD = re.compile(r"^@\{keyword\.(\w+)\}$")
_PARAM = re.compile(r"@\{param\.(\w+)\}")
_LINE_ANCHOR = re.compile(r"L(\d+)(?:-L\d+)?")
_JSX_IMPORT = re.compile(r"^\s*(?:import|export)\b.*(?:['\"]|<)")


def archived_translation_paths(manifest: dict) -> set[str]:
    # NB: The original manifest bytes identify the published corpus snapshots.
    translations = [
        entry for entry in manifest["files"]
        if entry["path"].startswith("parallel/dijkstra-translations/")
        and entry.get("source") == "dijkstra-translations"
        and entry["role"] in {"document", "license"}
    ]
    prefixes = tuple(manifest.get("document_prefixes", ["core/"]))
    if any(entry["role"] == "document" and entry["path"].startswith(prefixes) for entry in translations):
        return set()
    return {entry["path"] for entry in translations}


def prepare_corpus(manifest_path: Path) -> dict:
    """Verify source bytes and build the canonical texts, section tree, and links."""
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") not in (1, 2):
        raise ValueError(f"unsupported corpus manifest format: {manifest.get('format')!r}")
    document_prefixes = tuple(manifest.get("document_prefixes", ["core/"]))

    archived_paths = archived_translation_paths(manifest)
    seen = set()
    contents: dict[str, bytes] = {}
    for entry in manifest["files"]:
        name = entry["path"]
        if manifest["format"] == 1 and entry.get("access") == "admin":
            raise ValueError("Restricted documents require corpus manifest format 2")
        candidate = (root / name).resolve()
        if not candidate.is_relative_to(root) or name in seen:
            raise ValueError(f"invalid or duplicate manifest path: {name}")
        seen.add(name)
        try:
            data = candidate.read_bytes()
        except FileNotFoundError:
            if name in archived_paths:
                continue
            raise
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"corpus checksum mismatch: {name}")
        contents[name] = data

    pages = []
    sections: list[dict] = []
    diagnostics: list[dict] = []
    for entry in manifest["files"]:
        name = entry["path"]
        if entry["role"] != "document" or not name.startswith(document_prefixes):
            continue
        if manifest["format"] == 2 and "access" not in entry:
            raise ValueError(f"Missing document access for {name}")
        extension = PurePosixPath(name).suffix.lower()
        source_text = "" if extension in (".pdf", ".html") else contents[name].decode("utf-8-sig")
        page = _Page(entry, source_text, contents, sections, diagnostics)
        if extension == ".pdf":
            page.parse_pdf(contents[name], title=entry.get("title"), page_ranges=entry.get("page_ranges"))
        elif extension == ".html":
            page.parse_html(
                contents[name], selector=entry["selector"], heading_selector=entry.get("heading_selector"),
                title=entry.get("title"),
            )
        else:
            page.parse()
        pages.append(page)
    if not pages:
        raise ValueError("manifest has no core documents")
    return {
        "format": manifest["format"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "documents": [page.document for page in pages],
        "sections": sections,
        "links": _resolve_links(pages, manifest.get("redirects", {})),
        "verification_relations": _verification_relations(manifest["files"], contents, pages),
        "diagnostics": diagnostics,
    }


def _front_matter(lines: list[str]) -> tuple[int, str]:
    if not lines or lines[0].strip() != "---":
        return 0, ""
    for index, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            return index + 1, "\n".join(lines[1:index])
    raise ValueError("unterminated YAML front matter")


def _yaml_scalar(front: str, key: str) -> str | None:
    match = re.search(rf"^{key}:\s*(\S.*)$", front, re.MULTILINE)
    return match[1].strip().strip("\"'") if match else None


def _heading_fields(text: str) -> tuple[str, str | None]:
    title = re.sub(r"\s+#+$", "", text).strip()
    attributes = re.search(r"\s+\{([^{}]*)\}$", title)
    if not attributes:
        return title, None
    explicit = re.search(r"(?:^|\s)#([\w-]+)", attributes[1])
    return title[:attributes.start()], explicit[1] if explicit else None


def _slug(title: str) -> str:
    text = unicodedata.normalize("NFKC", title).casefold()
    return re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", text)).strip("-") or "section"


def _inline(text: str) -> tuple[str, list[str], list[str]]:
    links = []
    images = []

    def replace(match: re.Match[str]) -> str:
        image, label, href = match.groups()
        (images if image else links).append(href.strip("<>"))
        return label

    return _INLINE_LINK.sub(replace, text), links, images


def _markdown_events(lines: list[str], start: int, mdx: bool) -> Iterator[tuple[str, str, int, int]]:
    """Read source events with closed, one-based source line intervals."""
    cursor = start
    while cursor < len(lines):
        at = cursor
        raw = lines[cursor]
        cursor += 1
        fence = _FENCE.match(raw)
        if fence:
            marker, info = fence.groups()
            closer = re.compile(rf"^\s*{re.escape(marker[0])}{{{len(marker)},}}\s*$")
            while cursor < len(lines):
                cursor += 1
                if closer.match(lines[cursor - 1]):
                    break
            kind = "omit" if info.strip() == "src" else "code"
            yield kind, "\n".join(lines[at:cursor]), at + 1, cursor
        elif raw.lstrip().startswith("<!--"):
            while "-->" not in lines[cursor - 1] and cursor < len(lines):
                cursor += 1
            yield "comment", "", at + 1, cursor
        elif mdx and (tag := _TAG.match(raw)):
            while ">" not in lines[cursor - 1] and cursor < len(lines):
                cursor += 1
            kind = "resource" if tag[1] == "Resource" and raw.lstrip().startswith("<Resource") else "tag"
            yield kind, "\n".join(lines[at:cursor]), at + 1, cursor
        elif mdx and _JSX_IMPORT.match(raw):
            yield "omit", raw, at + 1, cursor
        elif raw.lstrip().startswith(("=== ", "--8<--")):
            yield "omit", raw, at + 1, cursor
        else:
            yield "line", raw, at + 1, cursor


class _Page:
    """Build one normalized page, assigning each block to exactly one section."""

    def __init__(
        self,
        entry: dict,
        source_text: str,
        contents: dict[str, bytes],
        sections: list[dict],
        diagnostics: list[dict],
    ) -> None:
        self.path = entry["path"]
        self.source = entry["source"]
        self.languages = entry["lang"].split("+")
        self.raw_lines = source_text.splitlines()
        self.body_start, self.front = _front_matter(self.raw_lines)
        self.document = {
            "id": self.path,
            "path": self.path,
            "source": self.source,
            "url": entry.get("url"),
            "references": entry.get("source_urls", []),
            "upstream_path": entry.get("upstream_path"),
            "front_matter": self.front,
            "text": "",
        }
        if "access" in entry:
            access = entry["access"]
            if access not in ("public", "admin"):
                raise ValueError(f"Invalid document access for {self.path}")
            self.document["access"] = access

        self.params = {}
        title = _yaml_scalar(self.front, "title")
        if self.source == "library-checker":
            metadata_path = str(PurePosixPath(self.path).with_name("info.toml"))
            if metadata_path not in contents:
                raise ValueError(f"missing problem metadata: {metadata_path}")
            meta = tomllib.loads(contents[metadata_path].decode())
            self.params = meta["params"]
            self.document["problem"] = {"metadata_path": metadata_path, "params": self.params}
            title = meta["title"]
        self.default_title = title or PurePosixPath(self.path).stem.replace("_", " ")
        self.document["title"] = self.default_title
        self.sections = sections
        self.diagnostics = diagnostics
        self.anchors: dict[str, str] = {}
        self.links: list[dict] = []
        self.root: dict | None = None
        self.stack: list[tuple[int, dict]] = []
        self.language: str | None = None
        self.localized: dict[tuple[str, str], dict] = {}
        self.parts: list[str] = []
        self.offset = 0

    def _section(self, title: str, parent: dict | None, anchor: str) -> dict:
        unique = anchor
        index = 1
        while unique in self.anchors:
            unique = f"{anchor}_{index}"
            index += 1
        ident = f"{self.source}:{self.path}#{unique}"
        self.anchors[unique] = ident
        section = {
            "id": ident,
            "document_id": self.path,
            "parent_id": parent["id"] if parent else None,
            "title": title,
            "title_path": [*parent["title_path"], title] if parent else [title],
            "ordinal": len(self.sections),
            "blocks": [],
        }
        self.sections.append(section)
        return section

    def _root(self) -> dict:
        if self.root is None:
            self.root = self._section(self.default_title, None, "document")
            self.stack.append((0, self.root))
        return self.root

    def _owner(self) -> dict:
        self._root()
        return self.stack[-1][1]

    def _block(self, text: str, first: int, last: int, *, page: int | None = None) -> None:
        value = text.strip()
        if not value:
            return
        owner = self._owner()
        languages = self.languages
        if self.language is not None:
            key = (owner["id"], self.language)
            if key not in self.localized:
                anchor = owner["id"].partition("#")[2]
                self.localized[key] = self._section(owner["title"], owner, f"{anchor}@{self.language}")
            owner = self.localized[key]
            languages = [self.language]
        if self.parts:
            self.offset += 2
        block = {
            "start": self.offset,
            "end": self.offset + len(value),
            "line_start": first,
            "line_end": last,
            "languages": languages,
        }
        if page is not None:
            block["page"] = page
        owner["blocks"].append(block)
        self.parts.append(value)
        self.offset += len(value)

    def _diagnostic(self, first: int, last: int, reason: str, *, page: int | None = None) -> None:
        item = {
            "path": self.path,
            "line_start": first,
            "line_end": last,
            "reason": reason,
        }
        if page is not None:
            item["page"] = page
        self.diagnostics.append(item)

    def _link(self, href: str, line: int) -> None:
        self.links.append({"source_section_id": self._owner()["id"], "url": href, "line": line})

    def _new_heading(self, match: re.Match[str], line: int) -> None:
        self.language = None
        level = len(match[1])
        title, explicit = _heading_fields(match[2])
        title, references, _ = _inline(title)
        if self.source == "library-checker" and (keyword := _KEYWORD.fullmatch(title)):
            title = keyword[1].capitalize()
        anchor = explicit or _slug(title)
        if self.root is None and (level == 1 or self.source == "nyaan-library"):
            self.root = self._section(title, None, anchor)
            self.document["title"] = title
            self.stack.append((level, self.root))
        else:
            self._start_child(title, anchor, level)
        self._block(title, line, line)
        for href in references:
            self._link(href, line)

    def _start_child(self, title: str, anchor: str, level: int) -> None:
        self._root()
        while len(self.stack) > 1 and self.stack[-1][0] >= level:
            self.stack.pop()
        child = self._section(title, self.stack[-1][1], anchor)
        self.stack.append((level, child))

    def parse_html(
        self, data: bytes, *, selector: str, heading_selector: str | None, title: str | None
    ) -> None:
        from .html_layout import extract_html

        try:
            blocks = list(extract_html(data, selector, heading_selector))
        except ValueError as exc:
            raise ValueError(f"{self.path}: {exc}") from exc
        if not blocks:
            raise ValueError(f"HTML has no extractable text: {self.path}")

        heading = next((block for block in blocks if block.level is not None), None)
        if heading:
            anchor = heading.anchors[0] if heading.anchors else _slug(heading.text)
            self.root = self._section(heading.text, None, anchor)
            self.document["title"] = heading.text
            self.stack.append((heading.level, self.root))
            self.root["html_anchor"] = heading.anchors[0] if heading.anchors else ""
        elif title:
            self.default_title = title
            self.document["title"] = title

        line = 1
        for block in blocks:
            if block.level is not None and block is not heading:
                anchor = block.anchors[0] if block.anchors else _slug(block.text)
                self._start_child(block.text, anchor, block.level)
                self._owner()["html_anchor"] = block.anchors[0] if block.anchors else ""
            owner = self._owner()
            owner.setdefault("html_anchor", "")
            for alias in block.anchors:
                self.anchors.setdefault(alias, owner["id"])
            count = len(block.text.splitlines())
            self._block(block.text, line, line + count - 1)
            for href in block.links:
                url = urljoin(self.document["url"], href)
                if urlsplit(url).scheme in ("http", "https"):
                    self._link(url, line)
            line += count
        self.document["text"] = "\n\n".join(self.parts)

    def parse_pdf(self, data: bytes, *, title: str | None, page_ranges: list[list[int]] | None) -> None:
        from .pdf_layout import extract_pdf

        selected = []
        if page_ranges is not None:
            if not isinstance(page_ranges, list) or not page_ranges:
                raise ValueError(f"Invalid PDF page ranges for {self.path}")
            for bounds in page_ranges:
                if (not isinstance(bounds, list) or len(bounds) != 2 or
                        any(type(value) is not int for value in bounds) or not 1 <= bounds[0] <= bounds[1]):
                    raise ValueError(f"Invalid PDF page range for {self.path}: {bounds!r}")
                selected.append((bounds[0], bounds[1]))

        try:
            pages = extract_pdf(data, page_ranges=selected)
        except ValueError as exc:
            raise ValueError(f"{self.path}: {exc}") from exc
        if not any(page.blocks for page in pages):
            raise ValueError(f"PDF has no extractable text: {self.path}")

        if title:
            self.default_title = title
            self.document["title"] = title
        self.document["indexed_pages"] = [page.number for page in pages if page.blocks]
        self._root()
        has_heading = False
        line = 1
        for page in pages:
            if not page.blocks:
                self._diagnostic(page.number, page.number, "missing_pdf_text", page=page.number)
                continue
            if not has_heading and page.blocks[0].heading_level is None:
                self._start_child(f"Страница {page.number}", f"page-{page.number}", 1)
            for block in page.blocks:
                if block.heading_level is not None:
                    if not has_heading:
                        del self.stack[1:]
                        has_heading = True
                    self._start_child(block.text, _slug(block.text), block.heading_level)
                count = len(block.text.splitlines())
                self._block(block.text, line, line + count - 1, page=page.number)
                line += count
        self.document["text"] = "\n\n".join(self.parts)

    def _resource(self, text: str, first: int, last: int) -> None:
        attrs = {key: quoted if quoted else single for key, quoted, single in _ATTR.findall(text)}
        title = attrs.get("title")
        if title:
            self._block(title, first, last)
        href = attrs.get("url")
        if href:
            if attrs.get("source") == "cp-algo":
                href = urljoin("https://cp-algorithms.com/", href)
            self._link(href, first)
        else:
            self._diagnostic(first, last, "resource without a static URL")

    def _parameter(self, match: re.Match[str]) -> str:
        if match[1] not in self.params:
            raise ValueError(f"unknown problem parameter {match[1]} in {self.path}")
        return str(self.params[match[1]])

    def parse(self) -> None:
        paragraph: list[tuple[int, str]] = []

        def flush() -> None:
            if paragraph:
                self._block("\n".join(text for _, text in paragraph), paragraph[0][0], paragraph[-1][0])
                paragraph.clear()

        mdx = self.path.endswith(".mdx")
        for kind, raw, first, last in _markdown_events(self.raw_lines, self.body_start, mdx):
            if kind != "line":
                flush()
                if kind == "code":
                    text = _PARAM.sub(self._parameter, raw) if self.params else raw
                    self._block(text, first, last)
                elif kind == "resource":
                    self._resource(raw, first, last)
                elif kind in {"omit", "tag"}:
                    self._diagnostic(first, last, "markup or media excluded")
                continue
            if heading := _HEADING.match(raw):
                flush()
                self._new_heading(heading, first)
                continue
            stripped = raw.strip()
            if not stripped:
                flush()
                continue
            if self.source == "library-checker":
                if language := _LANGUAGE.fullmatch(stripped):
                    flush()
                    self.language = language[1] if language[1] != "end" else None
                    continue
                if stripped.startswith("@{example."):
                    flush()
                    self._diagnostic(first, last, "sample fixture unavailable")
                    continue
                raw = _PARAM.sub(self._parameter, raw)
            text, links, images = _inline(raw)
            for href in links:
                self._link(href, first)
            if images:
                self._diagnostic(first, last, "image content excluded, caption retained")
            if text.strip():
                paragraph.append((first, text))
            else:
                flush()

        flush()
        self._root()
        self.document["text"] = "\n\n".join(self.parts)


def _verification_relations(entries: list[dict], contents: dict[str, bytes], pages: list[_Page]) -> list[dict]:
    """Record verification fixtures without indexing their source code."""
    by_upstream = {(page.source, page.document["upstream_path"]): page for page in pages}
    problems = {
        PurePosixPath(page.document["upstream_path"]).parent.name: page
        for page in pages if page.source == "library-checker"
    }
    relations = []
    for entry in entries:
        if entry["role"] != "verification_reference":
            continue
        fixture = contents[entry["path"]].decode("utf-8-sig")
        problem = re.search(
            r'^\s*#define\s+PROBLEM\s+"https://judge\.yosupo\.jp/problem/([^"/]+)/*"', fixture, re.MULTILINE
        )
        if not problem or problem[1] not in problems:
            continue
        target = problems[problem[1]]
        origin = posixpath.dirname(entry["upstream_path"])
        line = fixture.count("\n", 0, problem.start()) + 1
        for include in re.finditer(r'^\s*#include\s+"([^"]+\.hpp)"', fixture, re.MULTILINE):
            header = PurePosixPath(posixpath.normpath(posixpath.join(origin, include[1])))
            source = by_upstream.get((entry["source"], str(PurePosixPath("docs") / header.with_suffix(".md"))))
            if source:
                relations.append({
                    "kind": "verified_by",
                    "source_section_id": source.root["id"],
                    "target_section_id": target.root["id"],
                    "fixture": {"path": entry["path"], "line": line, "url": f"{entry['url']}#L{line}"},
                    "target_url": f"https://judge.yosupo.jp/problem/{problem[1]}",
                })
    return relations


def _public_urls(page: _Page) -> set[str]:
    urls = {page.document["url"]} if page.document["url"] else set()
    upstream = page.document["upstream_path"]
    if page.source == "cp-algorithms":
        slug = str(PurePosixPath(upstream).with_suffix(".html")).removeprefix("src/")
        urls.add(urljoin("https://cp-algorithms.com/", slug))
    elif page.source == "usaco-guide":
        urls.add(f"https://usaco.guide/gold/{_yaml_scalar(page.front, 'id')}")
    elif page.source == "hello-algo":
        slug = str(PurePosixPath(upstream).with_suffix("")).removeprefix("docs/")
        urls.add(urljoin("https://www.hello-algo.com/", slug))
    return urls


def _address(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return parts.netloc.lower(), unquote(parts.path).rstrip("/")


def _resolve_links(pages: list[_Page], redirects: dict[str, str]) -> list[dict]:
    by_path = {page.path: page for page in pages}
    by_address = {_address(url): page for page in pages for url in _public_urls(page)}
    links = []
    for page in pages:
        for record in page.links:
            href = redirects.get(record["url"], record["url"])
            parts = urlsplit(href)
            if not parts.path and not parts.netloc:
                target = page
            elif parts.netloc:
                target = by_address.get(_address(href))
            elif parts.path.startswith("/"):
                hosts = {"usaco-guide": "usaco.guide", "cp-algorithms": "cp-algorithms.com"}
                target = by_address.get((hosts.get(page.source, ""), unquote(parts.path).rstrip("/")))
            else:
                sibling = posixpath.normpath(posixpath.join(posixpath.dirname(page.path), unquote(parts.path)))
                target = by_path.get(sibling)
                if target is None and sibling.endswith(".html"):
                    target = by_path.get(sibling[:-5] + ".md")

            target_id = None
            if target:
                fragment = unquote(parts.fragment)
                if not fragment:
                    target_id = target.root["id"]
                elif parts.netloc == "github.com" and (line := _LINE_ANCHOR.fullmatch(fragment)):
                    number = int(line[1])
                    matching = next(
                        (section["id"] for section in target.sections
                         if section["document_id"] == target.path and
                         any(b["line_start"] <= number <= b["line_end"] for b in section["blocks"])),
                        None,
                    )
                    target_id = matching
                else:
                    target_id = target.anchors.get(fragment)
            links.append({**record, "target_section_id": target_id})
    return links
