"""Intelligent paper/document indexing, semantic search, and auto-classification."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .config import DEFAULT_TOP_K, MAX_CHUNKS_PER_PAPER, TOPIC_DESCRIPTIONS
from .embedders import TextEmbedderProtocol
from .pdf_utils import chunk_pdf, extract_classification_text
from .vector_store import VectorStoreProtocol


@dataclass
class PaperSearchResult:
    """Aggregated semantic search result for a paper."""

    path: str
    filename: str
    score: float
    page: int
    snippet: str


@dataclass
class ClassificationResult:
    """Result of classifying and optionally moving a single paper."""

    source_path: Path
    destination_path: Path
    topic: str
    confidence: float
    all_scores: Dict[str, float]
    moved: bool


def _stable_file_id(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def _parse_topics(topics: Sequence[str] | str) -> List[str]:
    if isinstance(topics, str):
        parsed = [t.strip() for t in topics.split(",") if t.strip()]
    else:
        parsed = [t.strip() for t in topics if t.strip()]
    if not parsed:
        raise ValueError("At least one topic must be provided via --topics.")
    return parsed


def _topic_prompts(topic: str) -> List[str]:
    for key, descriptions in TOPIC_DESCRIPTIONS.items():
        if key.lower() == topic.lower():
            return [f"{topic}: {description}" for description in descriptions]
    return [f"Academic research paper about {topic}."]


def _resolve_collision(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        alt = dest_dir / f"{stem}_{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1


class PaperManager:
    """Manages PDF indexing, semantic retrieval, and topic-based organization."""

    def __init__(
        self,
        store: VectorStoreProtocol,
        embedder: TextEmbedderProtocol,
    ) -> None:
        self.store = store
        self.embedder = embedder

    def index_single_paper(self, pdf_path: Path, topic: str | None = None) -> int:
        """Extract, chunk, embed, and upsert a single PDF into the vector store."""
        pdf_path = pdf_path.resolve()
        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        chunks = chunk_pdf(pdf_path, max_chunks=MAX_CHUNKS_PER_PAPER)
        if not chunks:
            return 0

        # Remove stale chunks for the same file before upserting
        self.store.delete_where("path", str(pdf_path))

        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode_texts(texts)
        file_hash = _stable_file_id(pdf_path)

        ids = [f"paper_{file_hash}_c{c.chunk_index}" for c in chunks]
        metadatas = [
            {
                "path": str(pdf_path),
                "filename": pdf_path.name,
                "page": int(c.page),
                "chunk_index": int(c.chunk_index),
                "topic": topic or "",
            }
            for c in chunks
        ]
        self.store.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        return len(chunks)

    def index_directory(self, dir_path: Path, recursive: bool = True) -> Dict[str, int]:
        """Index all PDF files under a directory."""
        dir_path = dir_path.resolve()
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Directory not found: {dir_path}")

        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = sorted(p for p in dir_path.glob(pattern) if p.is_file())

        indexed_files = 0
        indexed_chunks = 0
        skipped_files = 0

        for pdf in pdf_files:
            try:
                count = self.index_single_paper(pdf)
                if count > 0:
                    indexed_files += 1
                    indexed_chunks += count
                else:
                    skipped_files += 1
            except Exception as exc:
                print(f"[WARN] Failed to index {pdf.name}: {exc}")
                skipped_files += 1

        return {
            "total_found": len(pdf_files),
            "indexed_files": indexed_files,
            "indexed_chunks": indexed_chunks,
            "skipped_files": skipped_files,
            "store_count": self.store.count(),
        }

    def classify_paper(self, pdf_path: Path, topics: Sequence[str] | str) -> tuple[str, float, Dict[str, float]]:
        """Predict the best-matching topic for a PDF via zero-shot semantic similarity."""
        topic_list = _parse_topics(topics)
        paper_text = extract_classification_text(pdf_path)
        paper_vec = self.embedder.encode_texts([paper_text])[0]
        anchors: List[str] = []
        owners: List[int] = []
        for index, topic in enumerate(topic_list):
            prompts = _topic_prompts(topic)
            anchors.extend(prompts)
            owners.extend([index] * len(prompts))
        anchor_vecs = self.embedder.encode_texts(anchors)

        # A topic covers several related concepts. Average its two strongest
        # anchors so a single keyword hit cannot win, while anchors for other
        # subtopics do not dilute the evidence for the best-matching facets.
        scores: Dict[str, float] = {}
        similarities = anchor_vecs @ paper_vec
        for index, topic in enumerate(topic_list):
            members = np.sort(similarities[[owner == index for owner in owners]])[::-1]
            scores[topic] = float(members[: min(2, len(members))].mean())
        best_topic = max(scores, key=lambda t: scores[t])
        return best_topic, scores[best_topic], scores

    def add_paper(
        self,
        pdf_path: Path,
        topics: Sequence[str] | str,
        output_dir: Path | None = None,
        copy_file: bool = False,
        dry_run: bool = False,
    ) -> ClassificationResult:
        """Classify a paper, move (or copy) it to `<output_dir>/<topic>/`, and index it."""
        pdf_path = pdf_path.resolve()
        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        best_topic, confidence, scores = self.classify_paper(pdf_path, topics)
        base_dir = output_dir.resolve() if output_dir else pdf_path.parent
        target_dir = base_dir / best_topic
        dest_path = _resolve_collision(target_dir, pdf_path.name)

        moved = False
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            if copy_file and dest_path.resolve() == pdf_path:
                dest_path = _resolve_collision(target_dir, f"{pdf_path.stem}_copy{pdf_path.suffix}")
            if pdf_path.parent.resolve() != target_dir.resolve() or copy_file:
                if copy_file:
                    shutil.copy2(pdf_path, dest_path)
                else:
                    shutil.move(str(pdf_path), str(dest_path))
                    # Remove stale index entry at old path
                    self.store.delete_where("path", str(pdf_path))
                    moved = True
            else:
                dest_path = pdf_path
            # Copies share the original paper's index entry; indexing the archive
            # path would return the same paper twice and stale paths after moves.
            if not copy_file:
                self.index_single_paper(dest_path, topic=best_topic)

        return ClassificationResult(
            source_path=pdf_path,
            destination_path=dest_path,
            topic=best_topic,
            confidence=confidence,
            all_scores=scores,
            moved=moved,
        )

    def organize_papers(
        self,
        dir_path: Path,
        topics: Sequence[str] | str,
        output_dir: Path | None = None,
        copy_file: bool = False,
        dry_run: bool = False,
    ) -> List[ClassificationResult]:
        """Batch-classify and organize all top-level PDFs in a folder."""
        dir_path = dir_path.resolve()
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Directory not found: {dir_path}")

        pdf_files = sorted(p for p in dir_path.glob("*.pdf") if p.is_file())
        results: List[ClassificationResult] = []
        dest_root = output_dir.resolve() if output_dir else dir_path

        for pdf in pdf_files:
            try:
                res = self.add_paper(
                    pdf_path=pdf,
                    topics=topics,
                    output_dir=dest_root,
                    copy_file=copy_file,
                    dry_run=dry_run,
                )
                results.append(res)
            except Exception as exc:
                print(f"[WARN] Failed to organize {pdf.name}: {exc}")
        return results

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> List[PaperSearchResult]:
        """Semantically search indexed papers, deduplicating by file while keeping best chunk."""
        if not query.strip() or top_k <= 0:
            return []
        query_vec = self.embedder.encode_texts([query])[0]
        total = self.store.count()
        if total == 0:
            return []
        # A paper may occupy many top chunks. Widen the chunk window until
        # top_k distinct papers are found or the whole index has been scanned.
        requested = min(total, max(top_k * 5, 20))
        while True:
            raw_hits = self.store.query(query_vec, top_k=requested)
            best_by_path: Dict[str, PaperSearchResult] = {}
            for hit in raw_hits:
                meta = hit.metadata
                path = str(meta.get("path", ""))
                if not path or path in best_by_path:
                    continue
                snippet = " ".join(hit.document.split())
                if len(snippet) > 220:
                    snippet = snippet[:217] + "..."
                best_by_path[path] = PaperSearchResult(
                    path=path,
                    filename=str(meta.get("filename", Path(path).name)),
                    score=hit.score,
                    page=int(meta.get("page", 1)),
                    snippet=snippet,
                )
                if len(best_by_path) >= top_k:
                    return list(best_by_path.values())
            if len(raw_hits) < requested or requested >= total:
                return list(best_by_path.values())
            requested = min(total, requested * 2)
