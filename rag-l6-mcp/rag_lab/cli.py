"""Command-line entry points for the L6 project."""

import argparse
import json
from pathlib import Path
import tempfile


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Normalize the pinned input corpus")
    prepare.add_argument("--manifest", type=Path, default="../rag-l6-corpus/manifest.json")
    prepare.add_argument("--out", type=Path, default="artifacts/corpus.json")

    index = commands.add_parser("index", help="Build both exact vector matrices")
    index.add_argument("--prepared", type=Path, default="artifacts/corpus.json")
    index.add_argument("--out", type=Path, default="artifacts/index")

    search = commands.add_parser("search", help="Inspect one ranked result")
    search.add_argument("--index", type=Path, default="artifacts/index")
    search.add_argument("--mode", choices=["baseline", "structure", "section_direct"], default="structure")
    search.add_argument("--retrieval", choices=["dense", "full-text", "hybrid"], default="dense")
    search.add_argument("--query", required=True)
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--trace", action="store_true")
    search.add_argument("--rerank", action="store_true", help="rerank up to 100 sections with a cross-encoder")
    search.add_argument("--extra-context", action="store_true", help="include bounded supporting excerpts")

    evaluate = commands.add_parser("evaluate", help="Run the paired L6 evaluation")
    evaluate.add_argument("--index", type=Path, default="artifacts/index")
    evaluate.add_argument("--dev", type=Path, default="eval/dev.jsonl")
    evaluate.add_argument("--test", type=Path, default="eval/test.jsonl")
    evaluate.add_argument("--dataset", choices=["dev", "test"], default="test")
    evaluate.add_argument("--out", type=Path, default="results/l6")

    compare = commands.add_parser("compare-retrieval", help="Compare dense, full-text and hybrid on the same questions")
    compare.add_argument("--index", type=Path, default="artifacts/study-index")
    compare.add_argument("--dataset", type=Path, default="eval/test.jsonl")
    compare.add_argument("--mode", choices=["baseline", "structure", "section_direct"], default="structure")
    compare.add_argument("--out", type=Path, default="results/retrieval-comparison.json")

    reranking = commands.add_parser("compare-reranking", help="Measure candidate recall and nDCG before and after reranking")
    reranking.add_argument("--index", type=Path, default="artifacts/study-index")
    reranking.add_argument("--dataset", type=Path, default="eval/test.jsonl")
    reranking.add_argument("--mode", choices=["baseline", "structure", "section_direct"], default="structure")
    reranking.add_argument("--out", type=Path, default="results/reranking-comparison.json")

    language = commands.add_parser("languages", help="Run the multilingual follow-up")
    language.add_argument("--index", type=Path, default="artifacts/index")
    language.add_argument("--passages", type=Path, default="eval/language_passages.jsonl")
    language.add_argument("--cases", type=Path, default="eval/language_queries.jsonl")
    language.add_argument("--out", type=Path, default="results/languages")

    visual_index = commands.add_parser("visual-index", help="Build an index of public image embeddings")
    visual_index.add_argument("--manifest", type=Path, default="artifacts/visual-sources/manifest.json")
    visual_index.add_argument("--out", type=Path, default="artifacts/visual-index")

    visual_search = commands.add_parser("visual-search", help="Find images by text")
    visual_search.add_argument("--index", type=Path, default="artifacts/visual-index")
    visual_search.add_argument("--query", required=True)
    visual_search.add_argument("--k", type=int, default=3)
    visual_search.add_argument("--describe", action="store_true", help="ask a VLM to read the best image")
    visual_search.add_argument("--question", help="separate question about the retrieved image for --describe")
    visual_search.add_argument("--model", default="gpt-6-sol", help="Codex model for --describe")
    return parser


def execute(args: argparse.Namespace) -> object:
    if args.command == "prepare":
        from rag_lab.corpus import prepare_corpus

        corpus = prepare_corpus(args.manifest)
        write_json(args.out, corpus)
        return {
            "prepared": str(args.out),
            "documents": len(corpus["documents"]),
            "sections": len(corpus["sections"]),
        }

    if args.command in ("visual-index", "visual-search"):
        from rag_lab.visual import SiglipEncoder, build_visual_index, load_visual_index, read_visual_image, search_images

        if args.command == "visual-search" and args.question is not None and not args.describe:
            raise ValueError("--question requires --describe")
        encoder = SiglipEncoder()
        if args.command == "visual-index":
            return {"index": str(args.out), "snapshot_id": build_visual_index(args.manifest, args.out, encoder)}
        index = load_visual_index(args.index, encoder.identity)
        result = search_images(index, encoder.encode_query, args.query, args.k)
        if args.describe:
            from rag_lab.visual_answer import VisualAnswerError, describe_image

            best = result["hits"][0]
            suffix = Path(best["image_path"]).suffix
            with tempfile.TemporaryDirectory(prefix="rag-visual-") as directory:
                image = Path(directory) / f"evidence{suffix}"
                image.write_bytes(read_visual_image(index, best["image_path"]))
                try:
                    question = args.query if args.question is None else args.question
                    answer = describe_image(question, image, model=args.model)
                except VisualAnswerError as exc:
                    raise ValueError(str(exc)) from exc
            result["description"] = {"image_id": best["id"], "model": args.model, "answer": answer}
        return result

    from rag_lab.index import build_index, load_index

    rerank = None
    if args.command == "search" and args.rerank:
        from rag_lab.reranker import CrossEncoderReranker

        rerank = CrossEncoderReranker()
    if args.command == "search" and args.retrieval == "full-text":
        from rag_lab.lexical import FullTextIndex
        from rag_lab.search import search_sections

        view = load_index(args.index, args.mode)
        return search_sections(
            view, None, args.query, args.k, trace=args.trace,
            extra_context=args.extra_context, full_text=FullTextIndex(view), rerank=rerank,
        )

    from rag_lab.embeddings import E5Encoder

    encoder = E5Encoder()
    if args.command == "index":
        corpus = json.loads(args.prepared.read_text(encoding="utf-8"))
        snapshot_id = build_index(corpus, args.out, encoder)
        return {"index": str(args.out), "snapshot_id": snapshot_id}
    if args.command == "search":
        from rag_lab.search import search_sections

        view = load_index(args.index, args.mode, encoder.identity)
        full_text = None
        if args.retrieval == "hybrid":
            from rag_lab.lexical import FullTextIndex

            full_text = FullTextIndex(view)
        return search_sections(
            view, encoder.encode_query, args.query, args.k,
            trace=args.trace, extra_context=args.extra_context,
            full_text=full_text, hybrid=args.retrieval == "hybrid", rerank=rerank,
        )
    if args.command in ("compare-retrieval", "compare-reranking"):
        view = load_index(args.index, args.mode, encoder.identity)
        if args.command == "compare-reranking":
            from rag_lab.evaluation import compare_reranking
            from rag_lab.reranker import CrossEncoderReranker

            cross_encoder = CrossEncoderReranker()
            report = compare_reranking(view, encoder.encode_query, cross_encoder, args.dataset)
            report["reranker"] = cross_encoder.identity
        else:
            from rag_lab.evaluation import compare_retrieval

            report = compare_retrieval(view, encoder.encode_query, args.dataset)
        write_json(args.out, report)
        return {"report": str(args.out), "metrics": report["metrics"]["all"]}
    if args.command == "languages":
        from rag_lab.languages import run_language_study

        view = load_index(args.index, "section_direct", encoder.identity)
        return run_language_study(view, encoder, args.passages, args.cases, args.out)

    from rag_lab.evaluation import run_evaluation, validate_datasets

    views = {
        mode: load_index(args.index, mode, encoder.identity)
        for mode in ("baseline", "structure", "section_direct")
    }
    questions = validate_datasets(args.dev, args.test, views["baseline"].corpus)
    dataset = args.dev if args.dataset == "dev" else args.test
    manifest = json.loads((args.index / "manifest.json").read_text(encoding="utf-8"))
    return run_evaluation(
        views,
        encoder.encode_query,
        dataset,
        args.out,
        questions=questions[args.dataset],
        index_manifest=manifest,
    )


def main() -> None:
    parser = arguments()
    args = parser.parse_args()
    try:
        result = execute(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
