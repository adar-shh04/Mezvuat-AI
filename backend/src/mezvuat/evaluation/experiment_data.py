"""What a retrieval experiment runs on: a public BEIR dataset, or the owner-labelled domain dataset (ADR-0007)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from mezvuat.evaluation import domain
from mezvuat.evaluation.beir import BeirDataset, download_dataset, load_dataset, split_dev_from_train
from mezvuat.evaluation.metrics import DEFAULT_METRICS
from mezvuat.evaluation.review import effective_labels
from mezvuat.retrieval.types import ChunkPayload, ChunkRecord, ChunkStore, Filters

EXPERIMENT_WORKSPACE = "experiment"


@dataclass(frozen=True)
class ExperimentData:
    name: str
    doc_ids: list[str]
    payloads: list[ChunkPayload]
    lexical_texts: list[str]
    embed_texts: list[str]
    store: ChunkStore
    queries: Mapping[str, str]
    qrels: Mapping[str, Mapping[str, int]]
    digest_param: str
    digest: str
    filters: Filters
    collapse_duplicates: bool
    exact_dense: bool  # exact cosine search in memory instead of a Qdrant collection
    metrics: tuple[str, ...] = DEFAULT_METRICS
    extra_params: dict[str, str] = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------------------ BEIR


class BeirStore:
    """The BEIR corpus as a ChunkStore: a real data source for experiments, not a stand-in."""

    def __init__(self, dataset: BeirDataset) -> None:
        self._records = {
            doc.doc_id: ChunkRecord(
                chunk_id=doc.doc_id,
                workspace_id=EXPERIMENT_WORKSPACE,
                document_id=doc.doc_id,
                document_version_id=doc.doc_id,
                text=doc.full_text,
                text_sha256=doc.doc_id,  # corpus ids are unique documents; no cross-version collapse applies
                embed_text=doc.full_text,
                ordinal=0,
                char_start=0,
                char_end=len(doc.full_text),
                page_start=None,
                page_end=None,
                section_path=(),
                section_kind="body",
            )
            for doc in dataset.corpus.values()
        }

    def get_many(self, workspace_id: str, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        return {cid: self._records[cid] for cid in chunk_ids if cid in self._records}


def _beir_payload(doc_id: str) -> ChunkPayload:
    return ChunkPayload(
        chunk_id=doc_id,
        document_id=doc_id,
        document_version_id=doc_id,
        is_latest_version=True,
        published_at=None,
        section_kind="body",
    )


def load_beir(name: str, split: str, *, root: Path, seed: int) -> ExperimentData:
    directory, zip_sha = download_dataset(name, root)
    dataset = load_dataset(directory, name)
    qrels = split_dev_from_train(dataset.qrels["train"], seed=seed)[1] if split == "dev" else dataset.qrels[split]
    ids = sorted(dataset.corpus)
    texts = [dataset.corpus[d].full_text for d in ids]
    return ExperimentData(
        name=name,
        doc_ids=ids,
        payloads=[_beir_payload(d) for d in ids],
        lexical_texts=texts,
        embed_texts=texts,
        store=BeirStore(dataset),
        queries=dataset.queries,
        qrels=qrels,
        digest_param="dataset_zip_sha256",
        digest=zip_sha,
        filters=Filters(exclude_section_kinds=frozenset()),
        collapse_duplicates=False,
        exact_dense=False,
    )


# ---------------------------------------------------------------------------------------------------------- domain


class IncompleteLabelsError(RuntimeError):
    pass


def _file_digest(path: Path) -> str:
    """Newline-independent, so a checkout with CRLF gives the same dataset version."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_domain(chunks: dict[str, domain.DomainChunk], dataset_dir: Path, split: str) -> ExperimentData:
    """The domain dataset, searched the way its label pools were built (`mezvuat-dataset pool`).

    Only human labels are used. A passage outside the pool has no label and counts as not relevant, so `judged@10` is
    reported next to the metrics.
    """
    label_file = dataset_dir / "labels" / f"{split}.human.jsonl"
    if not label_file.exists():
        raise IncompleteLabelsError(f"no human labels for split {split!r}")
    labels = effective_labels(domain.read_jsonl(label_file))
    pools = [p for p in domain.read_jsonl(dataset_dir / "pools.jsonl") if p["split"] == split]
    qrels: dict[str, dict[str, int]] = {}
    missing = 0
    for pool in pools:
        grades = qrels.setdefault(pool["query_id"], {})
        for candidate in pool["candidates"]:
            record = labels.get((pool["query_id"], candidate["chunk_id"]))
            if record is None:
                missing += 1
            else:
                grades[candidate["chunk_id"]] = int(record["grade"])
    if missing or not qrels:
        raise IncompleteLabelsError(f"{missing} pooled passages of split {split!r} have no human label")
    unknown = {c for grades in qrels.values() for c in grades} - chunks.keys()
    if unknown:
        raise IncompleteLabelsError(f"{len(unknown)} labelled passages are not in the corpus")

    ids = sorted(chunks)
    store = domain.CorpusStore(chunks)
    records = store.get_many("domain", ids)
    parts = [_file_digest(dataset_dir / name) for name in ("queries.jsonl", "pools.jsonl")] + [_file_digest(label_file)]
    return ExperimentData(
        name=domain.DATASET_VERSION,
        doc_ids=ids,
        payloads=[
            ChunkPayload(c, chunks[c].arxiv_id, chunks[c].arxiv_id, True, None, chunks[c].section_kind) for c in ids
        ],
        lexical_texts=[chunks[c].text for c in ids],
        embed_texts=[records[c].embed_text for c in ids],
        store=store,
        queries={q["query_id"]: q["text"] for q in domain.read_jsonl(dataset_dir / "queries.jsonl")},
        qrels=qrels,
        digest_param="dataset_version_sha256",
        digest=hashlib.sha256("".join(parts).encode()).hexdigest(),
        filters=Filters(),
        collapse_duplicates=True,
        exact_dense=True,
        metrics=(*DEFAULT_METRICS, "judged@10"),
        extra_params={"labels_sha256": parts[-1], "corpus_digest": domain.corpus_digest(chunks.values())},
    )
