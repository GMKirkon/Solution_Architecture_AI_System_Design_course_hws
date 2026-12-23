from collections import Counter
import json
from pathlib import Path

import pytest

from rag_lab.answer_eval import score_answers
from rag_lab.corpus import prepare_corpus
from rag_lab.evaluation import EvidenceSpan, covers_evidence, load_questions, rank_metrics, validate_datasets


ROOT = Path(__file__).resolve().parents[1]
CORPUS_MANIFEST = ROOT.parent / "rag-l6-corpus" / "manifest.json"


@pytest.mark.parametrize(
    ("rank", "result"),
    [(1, (1, 1.0)), (5, (1, 0.2)), (6, (0, 1 / 6)), (10, (0, 0.1)), (11, (0, 0.0)), (None, (0, 0.0))],
)
def test_hit_and_reciprocal_rank_have_different_cutoffs(rank, result):
    assert rank_metrics(rank) == result


def test_evidence_requires_the_observed_text_and_contiguous_source_coordinates():
    document = "left wanted words right"
    span = EvidenceSpan("child", "document", 5, 17, "source.md", 3, "wanted words")
    left = {"source_section_id": "child", "start": 2, "end": 11, "text": document[2:11]}
    right = {"source_section_id": "child", "start": 11, "end": 20, "text": document[11:20]}

    assert covers_evidence(span, [right, left], document)
    assert not covers_evidence(span, [left], document)
    assert not covers_evidence(span, [left, {**right, "source_section_id": "parent"}], document)
    assert not covers_evidence(span, [left, {**right, "text": "words"}], document)
    assert not covers_evidence(span, [left, {
        "source_section_id": "child", "start": 12, "end": 20, "text": document[12:20],
    }], document)


def test_answer_scoring_requires_cited_evidence_and_separates_refusals_from_errors():
    cited = "https://example.test/graph.md#L1"
    retrieved_only = "https://example.test/graph.md#L2"
    rows = [
        {
            "case": {
                "id": "answered", "answerable": True, "query": "What does BFS use?",
                "expected_facts": ["BFS uses a queue."],
            },
            "status": "answer", "answer": "BFS uses a queue. DFS uses a stack. The graph has five vertices.",
            "citations": [cited],
            "retrieval": {"hits": [{"fragments": [
                {"source_section_id": "bfs", "source_ref": {"url": cited}, "text": "BFS uses a\nqueue."},
                {"source_section_id": "dfs", "source_ref": {"url": retrieved_only}, "text": "DFS uses a stack."},
            ]}]},
        },
        {"case": {"id": "false-refusal", "answerable": True}, "status": "refusal"},
        {"case": {"id": "failure", "answerable": True}, "status": "error"},
        {"case": {"id": "absent", "answerable": False}, "status": "refusal"},
    ]
    review = {
        "id": "answered", "correct": True, "reason": "BFS is correctly described.",
        "claims": [
            {"claim": "BFS uses a queue.", "supported": True, "url": cited, "quote": "uses a queue"},
            {"claim": "DFS uses a stack.", "supported": True, "url": retrieved_only, "quote": "uses a stack"},
            {"claim": "The graph has five vertices.", "supported": True, "url": cited, "quote": "five vertices"},
        ],
    }

    report = score_answers(rows, [review])
    assert [claim["verified_support"] for claim in report["cases"][0]["claims"]] == [True, False, False]
    assert report["metrics"] == {
        "answer_accuracy": {"count": 1, "total": 3, "rate": 1 / 3},
        "fully_supported_answers": {"count": 0, "total": 1, "rate": 0.0},
        "supported_claims": {"count": 1, "total": 3, "rate": 1 / 3},
        "correct_refusals": {"count": 1, "total": 1, "rate": 1.0},
        "false_refusals": {"count": 1, "total": 3, "rate": 1 / 3},
        "execution_errors": {"count": 1, "total": 4, "rate": 1 / 4},
    }
    with pytest.raises(ValueError, match="exactly once"):
        score_answers(rows, [{**review, "id": "absent"}])


@pytest.mark.skipif(not CORPUS_MANIFEST.is_file(), reason="requires the prepared source corpus beside the repository")
def test_official_splits_resolve_real_evidence_and_different_directed_links():
    corpus = prepare_corpus(CORPUS_MANIFEST)
    splits = validate_datasets(ROOT / "eval/dev.jsonl", ROOT / "eval/test.jsonl", corpus)
    dev, test = splits["dev"], splits["test"]

    assert len(dev) == 5
    assert len(test) == 30
    assert Counter(question.type for question in test) == {
        "local": 10, "hierarchical": 10, "cross-reference": 10,
    }
    rows = (ROOT / "eval/test.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["target_section_id"] for row in rows] == [q.target_section_id for q in test]
    assert dev[0].target_section_id.endswith("#output@en")
    assert dev[-1].target_section_id.endswith("#priority_queue")
    assert dev[-1].xref is not None
    assert dev[-1].xref[0].endswith("dijkstra.md#implementation")
    assert len({q.xref for q in dev + test if q.xref}) == 11


@pytest.mark.skipif(not CORPUS_MANIFEST.is_file(), reason="requires the prepared source corpus beside the repository")
def test_wrong_cross_reference_destination_is_rejected(tmp_path):
    source = ROOT / "eval/dev.jsonl"
    row = json.loads(source.read_text(encoding="utf-8").splitlines()[-1])
    row["xref"]["line"] -= 1
    dataset = tmp_path / "wrong.jsonl"
    dataset.write_text(json.dumps(row), encoding="utf-8")
    corpus = prepare_corpus(CORPUS_MANIFEST)
    with pytest.raises(ValueError, match="resolved corpus link"):
        load_questions(dataset, corpus)


@pytest.mark.skipif(not CORPUS_MANIFEST.is_file(), reason="requires the source corpus beside the repository")
def test_official_evaluation_requires_ten_questions_per_type(tmp_path):
    rows = (ROOT / "eval/test.jsonl").read_text(encoding="utf-8").splitlines()
    corpus = prepare_corpus(CORPUS_MANIFEST)
    short_test = tmp_path / "short-test.jsonl"
    short_test.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected distribution"):
        validate_datasets(ROOT / "eval/dev.jsonl", short_test, corpus)


@pytest.mark.skipif(not CORPUS_MANIFEST.is_file(), reason="requires the source corpus beside the repository")
def test_declared_gold_must_match_the_source_selector(tmp_path):
    row = json.loads((ROOT / "eval/test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    row["target_section_id"] = "unrelated-section"
    dataset = tmp_path / "wrong-gold.jsonl"
    dataset.write_text(json.dumps(row), encoding="utf-8")
    corpus = prepare_corpus(CORPUS_MANIFEST)
    with pytest.raises(ValueError, match="Declared target_section_id"):
        load_questions(dataset, corpus)
