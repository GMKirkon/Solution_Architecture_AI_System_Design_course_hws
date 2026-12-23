"""Expose the local section search as a read-only stdio MCP tool."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import CallToolResult, TextContent, ToolAnnotations
import numpy as np
from pydantic import Field

from rag_lab.contracts import HybridRstSearchResult, QueryLengthError, RstSearchResult, SearchResult, SearchView, SectionHit
from rag_lab.document_route import (
    EXPAND_TOOL, FOLLOW_TOOL, MAX_MISSING_FACT, MAX_ROUTE_BUDGET, READ_TOOL, DocumentRoute, ExpandResult,
    FollowLinkResult, HybridRstExpandResult, ReadResult, RstExpandResult,
)
from rag_lab.search import search_sections

if TYPE_CHECKING:
    from rag_lab.lexical import FullTextIndex


def make_server(
    view: SearchView, encode_query: Callable[[str], np.ndarray] | None, *,
    extra_context: bool = False, full_text: "FullTextIndex | None" = None, hybrid: bool = False,
    rerank: Callable[[str, list[SectionHit]], list[float]] | None = None,
    route_budget: int = 0, rst: bool = False, hybrid_rst: bool = False,
) -> MCPServer:
    if hybrid_rst and not rst:
        raise ValueError("Hybrid RST requires RST mode")
    if rst and not route_budget:
        raise ValueError("An RST requires a document routing budget")
    server = MCPServer("l6_docs")
    annotations = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    routing = DocumentRoute(view, route_budget, rst=rst, hybrid_rst=hybrid_rst) if route_budget else None

    def retrieve(query: str, k: int) -> SearchResult:
        query = query.strip()
        if not query:
            raise ToolError("query must contain non-whitespace text")
        try:
            result = search_sections(
                view, encode_query, query, k, extra_context=extra_context,
                full_text=full_text, hybrid=hybrid, rerank=rerank,
            )
        except QueryLengthError as exc:
            raise ToolError(str(exc)) from exc
        response: SearchResult = {
            "snapshot_id": result["snapshot_id"],
            "mode": result["mode"],
            "hits": result["hits"],
        }
        if extra_context:
            response["additional_evidence"] = result["additional_evidence"]
        return response

    def search(
        query: Annotated[str, Field(min_length=1, max_length=2000)],
        k: Annotated[int, Field(ge=1, le=10, strict=True)] = 5,
    ) -> SearchResult:
        """Return ranked sections, source excerpts, and any configured additional evidence."""
        if routing is None:
            return retrieve(query, k)
        with routing.call(seed=True):
            response = retrieve(query, k)
            seed = routing.seed(response)
            if seed is not None:
                result: RstSearchResult = {**response, "rst": seed}
                return result
            return response

    def search_rst(
        query: Annotated[str, Field(min_length=1, max_length=2000)],
        k: Annotated[int, Field(ge=1, le=10, strict=True)] = 5,
    ) -> RstSearchResult:
        """Return ranked search hits and the complete heading trees with bounded initial RST windows."""
        return cast(RstSearchResult, search(query, k))

    def search_hybrid_rst(
        query: Annotated[str, Field(min_length=1, max_length=2000)],
        k: Annotated[int, Field(ge=1, le=10, strict=True)] = 5,
    ) -> HybridRstSearchResult:
        """Return ranked hits, initial RST windows, headings, and verified links to new documents."""
        return cast(HybridRstSearchResult, search(query, k))

    search_handler = search_rst if rst else search
    server.add_tool(search_hybrid_rst if hybrid_rst else search_handler, name="search_sections", annotations=annotations)

    if routing is not None:
        def expand_section(
            section_id: Annotated[str, Field(min_length=1, max_length=2000)],
            offset: Annotated[int, Field(ge=0, strict=True)] = 0,
        ) -> ExpandResult:
            """Discover neighbors of a returned section ID. Use next_offset for more children or links."""
            return routing.expand(section_id, offset)

        def expand_rst(
            section_id: Annotated[str, Field(min_length=1, max_length=2000)],
            offset: Annotated[int, Field(ge=0, strict=True)] = 0,
        ) -> RstExpandResult:
            """Replace one seed document's active text with this heading's page. Use next_offset for more."""
            return cast(RstExpandResult, routing.expand(section_id, offset))

        def expand_hybrid_rst(
            section_id: Annotated[str, Field(min_length=1, max_length=2000)],
            offset: Annotated[int, Field(ge=0, strict=True)] = 0,
        ) -> HybridRstExpandResult:
            """Replace one document's active text and offer verified cross-document links from this section."""
            return cast(HybridRstExpandResult, routing.expand(section_id, offset))

        def read_section(
            section_id: Annotated[str, Field(min_length=1, max_length=2000)],
            offset: Annotated[int, Field(ge=0, strict=True)] = 0,
        ) -> ReadResult:
            """Read citable source fragments from an already returned section ID. Use next_offset to continue."""
            return routing.read(section_id, offset)

        expand_handler = expand_rst if rst else expand_section
        server.add_tool(expand_hybrid_rst if hybrid_rst else expand_handler, name=EXPAND_TOOL, annotations=annotations)
        server.add_tool(
            read_section, name=READ_TOOL, annotations=annotations,
            description="Select citable fragments under a heading in its document's current RST window." if rst else None,
        )
        if hybrid_rst:
            @server.tool(name=FOLLOW_TOOL, annotations=annotations)
            def follow_link(
                link_id: Annotated[str, Field(min_length=1, max_length=80)],
                missing_fact: Annotated[str, Field(min_length=1, max_length=MAX_MISSING_FACT)],
                section_id: Annotated[str, Field(min_length=1, max_length=2000)] | None = None,
            ) -> FollowLinkResult:
                """Open a new document via an offered link. Optionally select a heading from the link preview."""
                return routing.follow(link_id, missing_fact, section_id)

    return server


def _add_visual_search(server: MCPServer, index_path: Path) -> None:
    from rag_lab.visual import SiglipEncoder, VisualSearchResult, load_visual_index, read_visual_image, search_images

    encoder = SiglipEncoder()
    index = load_visual_index(index_path, encoder.identity)

    @server.tool(
        name="search_images",
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    def search_visual(
        query: Annotated[str, Field(min_length=1, max_length=2000)],
        k: Annotated[int, Field(ge=1, le=3, strict=True)] = 2,
    ) -> Annotated[CallToolResult, VisualSearchResult]:
        """Return ranked public images and pixels in the same order."""
        try:
            result = search_images(index, encoder.encode_query, query, k)
            images = []
            for hit in result["hits"]:
                path = hit["image_path"]
                image_format = "png" if Path(path).suffix.lower() == ".png" else "jpeg"
                images.append(Image(data=read_visual_image(index, path), format=image_format).to_image_content())
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(result, ensure_ascii=False)), *images],
            structured_content=result,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--variant", choices=["baseline", "structure"], default="structure")
    parser.add_argument("--retrieval", choices=["dense", "full-text", "hybrid"], default="dense")
    parser.add_argument("--rerank", action="store_true", help="Rerank text results with a cross-encoder")
    parser.add_argument("--role", choices=["user", "admin"], default="user", help="Role of the local MCP client")
    parser.add_argument("--visual-index", type=Path, help="Enable image retrieval from a public visual snapshot")
    parser.add_argument("--extra-context", action="store_true", help="include bounded supporting excerpts")
    parser.add_argument(
        "--route-budget", type=int, default=0, help=f"Enable document routing for at most 1–{MAX_ROUTE_BUDGET} calls",
    )
    parser.add_argument("--rst", action="store_true", help="Navigate changing text windows in the initial document trees")
    parser.add_argument("--hybrid-rst", action="store_true", help="Allow following indexed links into new RST documents")
    args = parser.parse_args()
    if not 0 <= args.route_budget <= MAX_ROUTE_BUDGET:
        parser.error(f"--route-budget must be between 0 and {MAX_ROUTE_BUDGET}")
    if args.route_budget and args.visual_index is not None:
        parser.error("--route-budget and --visual-index require separate server processes")
    if args.rst and not args.route_budget:
        parser.error("--rst requires --route-budget")
    if args.hybrid_rst and not args.rst:
        parser.error("--hybrid-rst requires --rst")

    from rag_lab.index import load_index

    try:
        encoder = None
        if args.retrieval != "full-text":
            from rag_lab.embeddings import E5Encoder

            encoder = E5Encoder()
        view = load_index(
            args.index, args.variant, encoder.identity if encoder is not None else None, role=args.role,
        )
        full_text = None
        if args.retrieval != "dense":
            from rag_lab.lexical import FullTextIndex

            full_text = FullTextIndex(view)
        rerank = None
        if args.rerank:
            from rag_lab.reranker import CrossEncoderReranker

            rerank = CrossEncoderReranker()
        server = make_server(
            view, encoder.encode_query if encoder is not None else None,
            extra_context=args.extra_context, full_text=full_text, hybrid=args.retrieval == "hybrid",
            rerank=rerank, route_budget=args.route_budget, rst=args.rst, hybrid_rst=args.hybrid_rst,
        )
        if args.visual_index is not None:
            _add_visual_search(server, args.visual_index)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Could not open search snapshot: {exc}\n")
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
