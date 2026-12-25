"""Intelligent image indexing and text-to-image semantic search."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from .config import DEFAULT_TOP_K, IMAGE_EXTENSIONS
from .embedders import ImageEmbedderProtocol
from .vector_store import VectorStoreProtocol


@dataclass
class ImageSearchResult:
    """A single text-to-image retrieval result."""

    path: str
    filename: str
    score: float


def _stable_image_id(path: Path) -> str:
    return "img_" + hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


class ImageManager:
    """Manages local image library indexing and text-to-image retrieval."""

    def __init__(
        self,
        store: VectorStoreProtocol,
        embedder: ImageEmbedderProtocol,
    ) -> None:
        self.store = store
        self.embedder = embedder

    def index_directory(
        self,
        dir_path: Path,
        recursive: bool = True,
        batch_size: int = 32,
    ) -> Dict[str, int]:
        """Index all supported images inside a directory."""
        dir_path = dir_path.resolve()
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Directory not found: {dir_path}")

        iterator = dir_path.rglob("*") if recursive else dir_path.glob("*")
        image_paths = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        indexed = 0
        skipped = 0
        for start in range(0, len(image_paths), batch_size):
            batch = image_paths[start : start + batch_size]
            valid_paths: List[Path] = []
            for path in batch:
                if path.stat().st_size == 0:
                    skipped += 1
                    continue
                valid_paths.append(path)
            if not valid_paths:
                continue

            try:
                embeddings = self.embedder.encode_images(valid_paths)
            except Exception as exc:
                print(f"[WARN] Batch image encoding failed ({exc}); retrying one by one.")
                for path in valid_paths:
                    try:
                        emb = self.embedder.encode_images([path])
                        self.store.upsert(
                            ids=[_stable_image_id(path)],
                            embeddings=emb,
                            documents=[path.name],
                            metadatas=[{"path": str(path), "filename": path.name}],
                        )
                        indexed += 1
                    except Exception as inner_exc:
                        print(f"[WARN] Skipped {path.name}: {inner_exc}")
                        skipped += 1
                continue

            ids = [_stable_image_id(p) for p in valid_paths]
            docs = [p.name for p in valid_paths]
            metas = [{"path": str(p), "filename": p.name} for p in valid_paths]
            self.store.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)
            indexed += len(valid_paths)

        return {
            "total_found": len(image_paths),
            "indexed_images": indexed,
            "skipped_images": skipped,
            "store_count": self.store.count(),
        }

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[ImageSearchResult]:
        """Find local images best matching a natural-language query."""
        if not query.strip():
            return []
        query_vec = self.embedder.encode_queries([query])[0]
        hits = self.store.query(query_vec, top_k=top_k)
        return [
            ImageSearchResult(
                path=str(h.metadata.get("path", "")),
                filename=str(h.metadata.get("filename", h.document)),
                score=h.score,
            )
            for h in hits
        ]
