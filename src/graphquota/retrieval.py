from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np

from .candidates import Candidate


PathLike = Union[str, Path]


@dataclass(frozen=True)
class CorpusItem:
    evidence_id: str
    text: str


class PyseriniBM25:
    """Thin facade over Pyserini's LuceneSearcher; no BM25 is reimplemented."""

    def __init__(
        self, index_dir: PathLike, k1: float = 0.9, b: float = 0.4, language: str = "zh",
    ):
        try:
            from pyserini.search.lucene import LuceneSearcher
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        self._searcher = LuceneSearcher(str(index_dir))
        self._searcher.set_language(language)
        self._searcher.set_bm25(k1, b)

    def search(self, claim_id: int, claim: str, top_k: int = 50) -> list[Candidate]:
        results: list[Candidate] = []
        for rank, hit in enumerate(self._searcher.search(claim, k=top_k), start=1):
            raw_payload = getattr(hit, "raw", None)
            if raw_payload is not None:
                raw_payload = raw_payload() if callable(raw_payload) else raw_payload
            elif getattr(hit, "lucene_document", None) is not None:
                raw_payload = hit.lucene_document.get("raw")
            else:
                document = self._searcher.doc(str(hit.docid))
                raw_payload = None if document is None else document.raw()
            if raw_payload is None:
                raise RuntimeError(f"Stored raw document is missing for {hit.docid}")
            raw = json.loads(str(raw_payload))
            results.append(
                Candidate(
                    claim_id=claim_id,
                    evidence_id=str(hit.docid),
                    text=str(raw.get("contents", "")),
                    source_ranks={"bm25": rank},
                    source_scores={"bm25": float(hit.score)},
                )
            )
        return results


class BGEM3Encoder:
    """BGE-M3 adapter using FlagEmbedding's supported inference API."""

    def __init__(self, model_name: str = "BAAI/bge-m3", use_fp16: bool = True):
        try:
            from FlagEmbedding import BGEM3FlagModel
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        model_path = model_name
        if not Path(model_name).exists():
            model_path = snapshot_download(
                repo_id=model_name,
                ignore_patterns=[
                    "onnx/*",
                    "*.onnx",
                    "imgs/*",
                    "flax_model.msgpack",
                    "rust_model.ot",
                    "tf_model.h5",
                ],
            )
        self._model = BGEM3FlagModel(model_path, use_fp16=use_fp16)

    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        output = self._model.encode(
            list(texts), batch_size=batch_size, max_length=512, return_dense=True
        )
        return np.asarray(output["dense_vecs"], dtype=np.float32)

    def encode_corpus(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        output = self._model.encode(
            list(texts), batch_size=batch_size, max_length=512, return_dense=True
        )
        return np.asarray(output["dense_vecs"], dtype=np.float32)

    def encode_dense_sparse(
        self, texts: Sequence[str], batch_size: int = 32, max_length: int = 512,
    ) -> tuple[np.ndarray, list[dict[str, float]]]:
        """Encode dense and learned-sparse BGE-M3 representations in one pass."""

        output = self._model.encode(
            list(texts),
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = np.asarray(output["dense_vecs"], dtype=np.float32)
        sparse = [
            {str(token_id): float(weight) for token_id, weight in weights.items()}
            for weights in output["lexical_weights"]
        ]
        return dense, sparse


class FaissDenseIndex:
    """Exact inner-product FAISS index with a stable external ID map."""

    def __init__(self, index: Any, items: Sequence[CorpusItem]):
        self.index = index
        self.items = list(items)

    @classmethod
    def build(cls, vectors: np.ndarray, items: Sequence[CorpusItem]) -> "FaissDenseIndex":
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(items):
            raise ValueError("vectors must be [num_items, dim] and align with items")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, items)

    def search(
        self, claim_ids: Sequence[int], query_vectors: np.ndarray, top_k: int = 50,
    ) -> list[list[Candidate]]:
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        queries = np.asarray(query_vectors, dtype=np.float32)
        faiss.normalize_L2(queries)
        scores, indices = self.index.search(queries, top_k)
        groups: list[list[Candidate]] = []
        for claim_id, row_scores, row_indices in zip(claim_ids, scores, indices):
            current: list[Candidate] = []
            for rank, (score, item_index) in enumerate(zip(row_scores, row_indices), start=1):
                if item_index < 0:
                    continue
                item = self.items[int(item_index)]
                current.append(
                    Candidate(
                        claim_id=int(claim_id),
                        evidence_id=item.evidence_id,
                        text=item.text,
                        source_ranks={"bge_m3": rank},
                        source_scores={"bge_m3": float(score)},
                    )
                )
            groups.append(current)
        return groups

    def save(self, index_path: PathLike, id_map_path: PathLike) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        index_path = Path(index_path)
        id_map_path = Path(id_map_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        id_map_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with id_map_path.open("w", encoding="utf-8") as handle:
            for item in self.items:
                handle.write(json.dumps(item.__dict__, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_path: PathLike, id_map_path: PathLike) -> "FaissDenseIndex":
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        items = []
        with Path(id_map_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    items.append(CorpusItem(**json.loads(line)))
        return cls(faiss.read_index(str(index_path)), items)


class BGEReranker:
    """Off-the-shelf BGE reranker adapter; it is a baseline, not an innovation."""

    def __init__(
        self, model_name: str = "BAAI/bge-reranker-v2-m3", use_fp16: bool = True,
    ):
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as exc:
            raise RuntimeError("Install requirements-retrieval.txt on the server") from exc
        self._model = FlagReranker(model_name, use_fp16=use_fp16)

    def score(self, claim: str, evidence_texts: Sequence[str]) -> list[float]:
        pairs = [[claim, evidence] for evidence in evidence_texts]
        raw = self._model.compute_score(pairs, normalize=True)
        if np.isscalar(raw):
            return [float(raw)]
        return [float(value) for value in raw]
