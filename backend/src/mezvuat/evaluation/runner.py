"""Retrieval experiments over BEIR or the domain dataset, run through the production pipeline and logged to MLflow."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import platform
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mezvuat.core.config import get_settings
from mezvuat.evaluation import domain
from mezvuat.evaluation.experiment_data import EXPERIMENT_WORKSPACE, ExperimentData, load_beir, load_domain
from mezvuat.evaluation.metrics import (
    bootstrap_ci,
    evaluate,
    paired_comparison,
    per_query_metric,
)
from mezvuat.ml.models import CrossEncoderReranker, SentenceTransformerEmbedder, resolve_device
from mezvuat.ml.registry import get_embedder_spec, get_reranker_spec
from mezvuat.persistence.qdrant import DensePoint, QdrantDenseIndex
from mezvuat.retrieval.fusion import DEFAULT_RRF_K
from mezvuat.retrieval.lexical import Bm25Index
from mezvuat.retrieval.pipeline import RetrievalConfig, RetrievalPipeline
from mezvuat.retrieval.types import DenseRetriever, Filters, RetrievalMode, ScoredChunk

log = logging.getLogger("mezvuat.exp")


@dataclass(frozen=True)
class ConfigSpec:
    name: str
    mode: RetrievalMode
    embedder: str | None = None
    reranker: str | None = None
    rrf_k: int = DEFAULT_RRF_K
    candidate_depth: int = 100
    rerank_depth: int = 50


@dataclass(frozen=True)
class Comparison:
    baseline: str
    candidate: str


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    mlflow_experiment: str
    dataset: str
    split: str
    configs: tuple[ConfigSpec, ...]
    comparisons: tuple[Comparison, ...] = ()
    seed: int = 13
    k: int = 100
    device: str = "auto"
    extra: dict[str, Any] = field(default_factory=dict)


def load_spec(path: Path) -> ExperimentSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["configs"] = tuple(ConfigSpec(**c) for c in data["configs"])
    data["comparisons"] = tuple(Comparison(**c) for c in data.get("comparisons", []))
    return ExperimentSpec(**data)


def load_data(spec: ExperimentSpec) -> ExperimentData:
    if spec.dataset == domain.DATASET_VERSION:
        from mezvuat.evaluation.dataset_cli import DATASET_DIR, ensure_corpus

        return load_domain(ensure_corpus(), DATASET_DIR, spec.split)
    return load_beir(spec.dataset, spec.split, root=_cache_root() / "beir", seed=spec.seed)


class _SingleIndexLexical:
    def __init__(self, index: Bm25Index) -> None:
        self._index = index

    def search(self, workspace_id: str, query: str, k: int, filters: Filters) -> list[ScoredChunk]:
        return self._index.search(query, k, filters)


def _cache_root() -> Path:
    return Path(os.environ.get("MEZVUAT_DATA_ROOT", "data"))


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _collection(dataset: str, model_id: str) -> str:
    slug = model_id.split("/")[-1].lower().replace("_", "-")
    return f"exp__{dataset}__{slug}"


def build_dense_index(
    data: ExperimentData, embedder: SentenceTransformerEmbedder
) -> tuple[DenseRetriever, dict[str, float]]:
    """Embed the corpus into an in-memory exact index, or into Qdrant, where a complete collection is reused."""
    import torch

    index: QdrantDenseIndex | None = None
    cost_file = _cache_root() / "exp-cost" / f"{data.name}__{embedder.spec.model_id.replace('/', '_')}.json"
    if not data.exact_dense:
        index = QdrantDenseIndex.from_settings(get_settings(), _collection(data.name, embedder.spec.model_id))
        index.ensure_collection(embedder.dim)
        if index.count(EXPERIMENT_WORKSPACE) == len(data.doc_ids) and cost_file.exists():
            return index, json.loads(cost_file.read_text(encoding="utf-8"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    vectors = embedder.embed_documents(data.embed_texts)
    embed_seconds = time.perf_counter() - start
    cost = {
        "indexing_seconds": embed_seconds,
        "chunks_per_second": len(data.doc_ids) / embed_seconds,
        "n_chunks": float(len(data.doc_ids)),
        "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0.0,
    }
    if index is None:
        return domain.ExactDenseIndex(data.doc_ids, vectors, [p.section_kind for p in data.payloads]), cost
    index.upsert(
        [
            DensePoint(EXPERIMENT_WORKSPACE, payload, [float(x) for x in vector])
            for payload, vector in zip(data.payloads, vectors, strict=True)
        ]
    )
    cost_file.parent.mkdir(parents=True, exist_ok=True)
    cost_file.write_text(json.dumps(cost), encoding="utf-8")
    return index, cost


def write_run_file(path: Path, run: dict[str, list[tuple[str, float]]], tag: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for query_id in sorted(run):
            for rank, (doc_id, score) in enumerate(run[query_id], start=1):
                handle.write(f"{query_id} Q0 {doc_id} {rank} {score:.6f} {tag}\n")


def write_per_query(path: Path, table: dict[str, dict[str, float]], metrics: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", *metrics])
        for query_id in sorted(table):
            writer.writerow([query_id, *(f"{table[query_id][m]:.6f}" for m in metrics)])


def _percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def run_experiment(spec: ExperimentSpec, *, artifact_root: Path) -> list[dict[str, Any]]:
    import mlflow

    device = resolve_device(spec.device)
    data = load_data(spec)
    qrels = data.qrels
    log.info("dataset ready", extra={"dataset": data.name, "split": spec.split, "n_queries": len(qrels)})
    lexical_index = Bm25Index.build(data.payloads, data.lexical_texts)
    embedders: dict[str, SentenceTransformerEmbedder] = {}
    dense_indexes: dict[str, tuple[DenseRetriever, dict[str, float]]] = {}
    rerankers: dict[str, CrossEncoderReranker] = {}

    mlflow.set_experiment(spec.mlflow_experiment)
    git_sha = _git_sha()
    summaries: list[dict[str, Any]] = []
    per_query_by_config: dict[str, dict[str, dict[str, float]]] = {}
    for config in spec.configs:
        embedder_id = config.embedder
        needs_dense = config.mode != "bm25"
        if needs_dense and embedder_id is None:
            raise ValueError(f"config {config.name} needs an embedder")
        query_embedder: SentenceTransformerEmbedder | None = None
        dense: DenseRetriever | None = None
        cost: dict[str, float] = {}
        if needs_dense and embedder_id is not None:
            if embedder_id not in embedders:
                # Free the previous embedder before loading another: only 4 GB of VRAM.
                embedders.clear()
                _release_gpu()
                embedders[embedder_id] = SentenceTransformerEmbedder.from_model_id(
                    embedder_id, device=device, batch_size=spec.extra.get("embed_batch_size", 64)
                )
            query_embedder = embedders[embedder_id]
            if embedder_id not in dense_indexes:
                dense_indexes[embedder_id] = build_dense_index(data, query_embedder)
            dense, cost = dense_indexes[embedder_id]
        reranker: CrossEncoderReranker | None = None
        if config.mode == "hybrid_rrf_rerank":
            if config.reranker is None:
                raise ValueError(f"config {config.name} needs a reranker")
            if config.reranker not in rerankers:
                rerankers.clear()
                _release_gpu()
                rerankers[config.reranker] = CrossEncoderReranker.from_model_id(
                    config.reranker, device=device, batch_size=spec.extra.get("rerank_batch_size", 32)
                )
            reranker = rerankers[config.reranker]

        pipeline = RetrievalPipeline(
            lexical=_SingleIndexLexical(lexical_index),
            dense=dense if dense is not None else _NoDense(),
            embedder=query_embedder if query_embedder is not None else _NoEmbedder(),
            store=data.store,
            reranker=reranker,
        )
        retrieval_config = RetrievalConfig(
            mode=config.mode,
            candidate_depth=max(config.candidate_depth, spec.k),
            rerank_depth=config.rerank_depth,
            rrf_k=config.rrf_k,
            collapse_duplicates=data.collapse_duplicates,
        )
        run: dict[str, list[tuple[str, float]]] = {}
        timings: dict[str, list[float]] = {}
        for query_id in sorted(qrels):
            result = pipeline.retrieve(
                EXPERIMENT_WORKSPACE,
                data.queries[query_id],
                k=spec.k,
                config=retrieval_config,
                filters=data.filters,
            )
            run[query_id] = [(e.chunk.chunk_id, e.score) for e in result.evidence]
            for stage, milliseconds in result.timings_ms.items():
                timings.setdefault(stage, []).append(milliseconds)

        ranked = {query_id: [doc for doc, _ in rows] for query_id, rows in run.items()}
        metrics = evaluate(qrels, ranked, data.metrics)
        table: dict[str, dict[str, float]] = {query_id: {} for query_id in qrels}
        confidence: dict[str, tuple[float, float]] = {}
        for metric in data.metrics:
            values = per_query_metric(qrels, ranked, metric)
            for query_id, value in values.items():
                table[query_id][metric] = value
            confidence[metric] = bootstrap_ci(list(values.values()), seed=spec.seed)
        per_query_by_config[config.name] = table

        with mlflow.start_run(run_name=f"{spec.name}/{config.name}") as active:
            mlflow.log_params(
                {
                    **{f"config.{k}": str(v) for k, v in asdict(config).items()},
                    "dataset": spec.dataset,
                    data.digest_param: data.digest,
                    **data.extra_params,
                    "split": spec.split,
                    "n_queries": len(qrels),
                    "n_docs": len(data.doc_ids),
                    "seed": spec.seed,
                    "device": device,
                    "git_sha": git_sha,
                    "machine": platform.processor() or platform.machine(),
                    "embedder_revision": str(get_embedder_spec(embedder_id).revision) if embedder_id else "",
                    "reranker_revision": str(get_reranker_spec(config.reranker).revision) if config.reranker else "",
                    "lock_sha256": _lock_digest(),
                }
            )
            safe_metrics = {m.replace("@", "_at_"): value for m, value in metrics.items()}
            mlflow.log_metrics(safe_metrics)
            mlflow.log_metrics(
                {f"{m.replace('@', '_at_')}_ci_low": low for m, (low, _) in confidence.items()}
                | {f"{m.replace('@', '_at_')}_ci_high": high for m, (_, high) in confidence.items()}
            )
            latency = {f"latency_{stage}_p50_ms": _percentile(values, 50) for stage, values in timings.items()} | {
                f"latency_{stage}_p95_ms": _percentile(values, 95) for stage, values in timings.items()
            }
            mlflow.log_metrics(latency | {f"cost_{name}": value for name, value in cost.items()})
            directory_out = artifact_root / active.info.run_id
            directory_out.mkdir(parents=True, exist_ok=True)
            write_run_file(directory_out / "run.trec", run, config.name)
            write_per_query(directory_out / "per_query.csv", table, data.metrics)
            (directory_out / "config.json").write_text(json.dumps(asdict(config), indent=1), encoding="utf-8")
            mlflow.log_artifacts(str(directory_out))
            summaries.append(
                {
                    "run_id": active.info.run_id,
                    "config": config.name,
                    "dataset": spec.dataset,
                    "split": spec.split,
                    "n_queries": len(qrels),
                    "metrics": metrics,
                    "ci95": confidence,
                    "latency": latency,
                    "cost": cost,
                    data.digest_param: data.digest,
                }
            )
            log.info("config finished", extra={"config": config.name, "metrics": metrics})

    for comparison in spec.comparisons:
        base = per_query_by_config[comparison.baseline]
        candidate = per_query_by_config[comparison.candidate]
        for metric in ("ndcg@10", "recall@100", "mrr@10"):
            outcome = paired_comparison(
                {q: base[q][metric] for q in base},
                {q: candidate[q][metric] for q in candidate},
                metric=metric,
                seed=spec.seed,
            )
            summaries.append({"comparison": f"{comparison.candidate} - {comparison.baseline}", **asdict(outcome)})
            log.info(
                "comparison",
                extra=asdict(outcome) | {"pair": f"{comparison.candidate} - {comparison.baseline}"},
            )
    embedders.clear()
    rerankers.clear()
    return summaries


class _NoDense:
    def search(self, workspace_id: str, query_vector: list[float], k: int, filters: Filters) -> list[ScoredChunk]:
        raise AssertionError("dense retriever used in a lexical-only configuration")


class _NoEmbedder:
    def embed_query(self, query: str) -> list[float]:
        raise AssertionError("embedder used in a lexical-only configuration")


def _release_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _lock_digest() -> str:
    lock = Path("uv.lock")
    return hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else "unknown"
