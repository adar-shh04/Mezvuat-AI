from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mezvuat.evaluation import domain
from mezvuat.evaluation.domain import DomainChunk
from mezvuat.evaluation.experiment_data import IncompleteLabelsError, load_beir, load_domain
from mezvuat.evaluation.metrics import DEFAULT_METRICS, evaluate, judged_at_k
from mezvuat.evaluation.report import render


def chunk(cid: str, kind: str = "body") -> DomainChunk:
    return DomainChunk(cid, f"paper-{cid}", "v1", "val", "Title", ("2 Method",), kind, 1, 1, 90, f"text of {cid}", cid)


CHUNKS = {c: chunk(c) for c in ("a", "b", "c")} | {"r": chunk("r", kind="references")}


def label(query: str, cid: str, grade: int, **extra: Any) -> dict[str, Any]:
    return {"query_id": query, "chunk_id": cid, "split": "val", "grade": grade, "prelabel_grade": 2 - grade, **extra}


def write_dataset(tmp: Path, labels: list[dict[str, Any]]) -> Path:
    queries = [
        {"query_id": "q1", "split": "val", "text": "first?"},
        {"query_id": "t1", "split": "test", "text": "held out?"},
    ]
    pools = [
        {"query_id": "q1", "split": "val", "candidates": [{"chunk_id": "a"}, {"chunk_id": "b"}]},
        {"query_id": "t1", "split": "test", "candidates": [{"chunk_id": "c"}]},
    ]
    domain.write_jsonl(tmp / "queries.jsonl", queries)
    domain.write_jsonl(tmp / "pools.jsonl", pools)
    (tmp / "labels").mkdir()
    domain.write_jsonl(tmp / "labels" / "val.human.jsonl", labels)
    return tmp


def test_domain_qrels_are_the_latest_human_grades_of_one_split(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, [label("q1", "a", 0), label("q1", "b", 1), label("q1", "a", 2)])
    data = load_domain(CHUNKS, root, "val")
    assert data.qrels == {"q1": {"a": 2, "b": 1}}  # never the pre-label, never the test split
    assert data.metrics == (*DEFAULT_METRICS, "judged@10")


def test_domain_search_matches_how_the_pools_were_built(tmp_path: Path) -> None:
    data = load_domain(CHUNKS, write_dataset(tmp_path, [label("q1", "a", 2), label("q1", "b", 0)]), "val")
    assert data.doc_ids == ["a", "b", "c", "r"]
    assert data.filters.exclude_section_kinds == frozenset({"references"})
    assert data.collapse_duplicates and data.exact_dense
    assert data.lexical_texts[0] == "text of a"
    assert "Title" in data.embed_texts[0] and data.embed_texts[0].endswith("text of a")


def test_a_missing_or_retracted_label_stops_the_run(tmp_path: Path) -> None:
    retraction = {"query_id": "q1", "chunk_id": "b", "retracted": True}
    root = write_dataset(tmp_path, [label("q1", "a", 2), label("q1", "b", 1), retraction])
    with pytest.raises(IncompleteLabelsError, match="1 pooled passages"):
        load_domain(CHUNKS, root, "val")
    with pytest.raises(IncompleteLabelsError, match="no human labels"):
        load_domain(CHUNKS, root, "test")


def test_labels_for_passages_outside_the_corpus_stop_the_run(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, [label("q1", "a", 2), label("q1", "b", 0)])
    with pytest.raises(IncompleteLabelsError, match="not in the corpus"):
        load_domain({"a": CHUNKS["a"]}, root, "val")


def test_the_dataset_digest_ignores_newlines_and_follows_the_labels(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, [label("q1", "a", 2), label("q1", "b", 0)])
    first = load_domain(CHUNKS, root, "val").digest
    path = root / "labels" / "val.human.jsonl"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert load_domain(CHUNKS, root, "val").digest == first
    domain.write_jsonl(path, [label("q1", "a", 1), label("q1", "b", 0)])
    assert load_domain(CHUNKS, root, "val").digest != first


def test_beir_data_keeps_its_unfiltered_search(tmp_path: Path) -> None:
    root = tmp_path / "mini"
    (root / "qrels").mkdir(parents=True)
    rows = [{"_id": "d1", "title": "T", "text": "one"}, {"_id": "d2", "title": "", "text": "two"}]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (root / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": "one?"}), encoding="utf-8")
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq\td1\t1\n", encoding="utf-8")
    (tmp_path / "mini.zip.sha256").write_text("abc", encoding="ascii")
    data = load_beir("mini", "test", root=tmp_path, seed=13)
    assert data.qrels == {"q": {"d1": 1}}
    assert data.lexical_texts == data.embed_texts == ["T\none", "two"]
    assert not data.filters.exclude_section_kinds and not data.collapse_duplicates and not data.exact_dense
    assert (data.digest_param, data.digest, data.metrics) == ("dataset_zip_sha256", "abc", DEFAULT_METRICS)


def test_judged_share_counts_zero_grades_as_judged() -> None:
    assert judged_at_k({"a": 2, "b": 0}, ["a", "x", "b", "y"], 4) == 0.5
    assert judged_at_k({"a": 2}, [], 10) == 0.0
    assert evaluate({"q": {"a": 0}}, {"q": ["a"]}, ["judged@10"]) == {"judged@10": 1.0}


def test_the_report_shows_the_judged_share_only_where_it_was_measured(tmp_path: Path) -> None:
    def summary(name: str, metrics: tuple[str, ...]) -> Path:
        row = {
            "run_id": "12345678",
            "config": "bm25",
            "dataset": name,
            "split": "val",
            "n_queries": 1,
            "metrics": dict.fromkeys(metrics, 0.5),
            "ci95": dict.fromkeys(metrics, (0.4, 0.6)),
            "latency": {},
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps([row]), encoding="utf-8")
        return path

    assert "judged@10" not in render([summary("beir", DEFAULT_METRICS)])
    text = render([summary("domain", (*DEFAULT_METRICS, "judged@10"))])
    header, rule, row = [line for line in text.splitlines() if line.startswith("|")]
    assert "judged@10" in header
    assert header.count("|") == rule.count("|") == row.count("|")
