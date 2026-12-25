"""Persistent vector store wrapper around ChromaDB (with offline lite fallback)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence

import numpy as np


@dataclass
class SearchHit:
    """A single similarity search result."""

    item_id: str
    score: float  # Cosine similarity in [-1, 1], higher is better
    document: str
    metadata: Dict[str, Any]


class VectorStoreProtocol(Protocol):
    def upsert(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        documents: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        ...

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchHit]:
        ...

    def delete_where(self, key: str, value: Any) -> None:
        ...

    def count(self) -> int:
        ...


class ChromaVectorStore:
    """Embedded persistent vector store backed by ChromaDB."""

    def __init__(self, db_dir: Path, collection_name: str) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Run `pip install -r requirements.txt` first."
            ) from exc

        db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(db_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        documents: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self.collection.upsert(
            ids=list(ids),
            embeddings=embeddings.astype(np.float32).tolist(),
            documents=list(documents),
            metadatas=list(metadatas),
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchHit]:
        total = self.count()
        if total == 0:
            return []
        n_results = min(max(1, top_k), total)
        res = self.collection.query(
            query_embeddings=[query_embedding.astype(np.float32).tolist()],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        hits: List[SearchHit] = []
        for item_id, doc, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity
            score = float(1.0 - dist)
            hits.append(
                SearchHit(
                    item_id=item_id,
                    score=score,
                    document=doc or "",
                    metadata=meta or {},
                )
            )
        return hits

    def delete_where(self, key: str, value: Any) -> None:
        self.collection.delete(where={key: value})

    def count(self) -> int:
        return int(self.collection.count())


class LiteVectorStore:
    """Simple NumPy + JSON persistent vector store for offline testing only."""

    def __init__(self, db_dir: Path, collection_name: str) -> None:
        self.db_dir = db_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = db_dir / f"{collection_name}_meta.json"
        self.vec_path = db_dir / f"{collection_name}_vecs.npy"
        self._records: List[Dict[str, Any]] = []
        self._embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists() and self.vec_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as fh:
                self._records = json.load(fh)
            self._embeddings = np.load(self.vec_path)
        else:
            self._records = []
            self._embeddings = np.zeros((0, 0), dtype=np.float32)

    def _save(self) -> None:
        with self.meta_path.open("w", encoding="utf-8") as fh:
            json.dump(self._records, fh, ensure_ascii=False, indent=2)
        np.save(self.vec_path, self._embeddings)

    def upsert(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        documents: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        if not ids:
            return
        emb = embeddings.astype(np.float32)
        existing_idx = {rec["id"]: i for i, rec in enumerate(self._records)}
        new_records: List[Dict[str, Any]] = []
        new_vecs: List[np.ndarray] = []

        for i, item_id in enumerate(ids):
            rec = {
                "id": item_id,
                "document": documents[i],
                "metadata": metadatas[i],
            }
            if item_id in existing_idx:
                pos = existing_idx[item_id]
                self._records[pos] = rec
                self._embeddings[pos] = emb[i]
            else:
                new_records.append(rec)
                new_vecs.append(emb[i])

        if new_records:
            new_arr = np.stack(new_vecs, axis=0)
            if self._embeddings.size == 0:
                self._embeddings = new_arr
            else:
                self._embeddings = np.vstack([self._embeddings, new_arr])
            self._records.extend(new_records)
        self._save()

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchHit]:
        if not self._records or self._embeddings.size == 0:
            return []
        q = query_embedding.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        norms = np.linalg.norm(self._embeddings, axis=1)
        norms = np.where(norms == 0, 1.0, norms)
        sims = (self._embeddings @ q) / norms
        order = np.argsort(-sims)[: max(1, top_k)]
        hits: List[SearchHit] = []
        for idx in order:
            rec = self._records[int(idx)]
            hits.append(
                SearchHit(
                    item_id=rec["id"],
                    score=float(sims[int(idx)]),
                    document=rec["document"],
                    metadata=rec["metadata"],
                )
            )
        return hits

    def delete_where(self, key: str, value: Any) -> None:
        keep = [
            i for i, rec in enumerate(self._records) if rec["metadata"].get(key) != value
        ]
        if len(keep) == len(self._records):
            return
        self._records = [self._records[i] for i in keep]
        if keep:
            self._embeddings = self._embeddings[keep]
        else:
            self._embeddings = np.zeros((0, 0), dtype=np.float32)
        self._save()

    def count(self) -> int:
        return len(self._records)


def create_vector_store(
    db_dir: Path, collection_name: str, backend: str = "st"
) -> VectorStoreProtocol:
    if backend == "lite":
        return LiteVectorStore(db_dir=db_dir, collection_name=collection_name)
    return ChromaVectorStore(db_dir=db_dir, collection_name=collection_name)
