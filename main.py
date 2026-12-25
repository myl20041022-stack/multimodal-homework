#!/usr/bin/env python3
"""Unified CLI entry point for Local Multimodal AI Agent.

Examples:
    python main.py index_papers ./data/papers
    python main.py index_images ./data/coco128/images/train2017
    python main.py add_paper ./new_paper.pdf --topics "CV,NLP,RL"
    python main.py organize_papers ./data/papers --topics "CV,NLP,Multimodal,Generative,RL,Embodied"
    python main.py search_paper "What is the core architecture of Transformer?"
    python main.py search_image "sunset by the sea"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import (
    CLIP_MODEL_NAME,
    DEFAULT_DB_DIR,
    DEFAULT_TOP_K,
    IMAGES_COLLECTION,
    PAPERS_COLLECTION,
    TEXT_MODEL_NAME,
)
from src.embedders import create_image_embedder, create_text_embedder
from src.image_manager import ImageManager
from src.paper_manager import PaperManager
from src.vector_store import create_vector_store


def _build_paper_manager(args: argparse.Namespace) -> PaperManager:
    store = create_vector_store(Path(args.db_dir), PAPERS_COLLECTION, backend=args.backend)
    embedder = create_text_embedder(backend=args.backend, model_name=args.text_model)
    return PaperManager(store=store, embedder=embedder)


def _build_image_manager(args: argparse.Namespace) -> ImageManager:
    store = create_vector_store(Path(args.db_dir), IMAGES_COLLECTION, backend=args.backend)
    embedder = create_image_embedder(backend=args.backend, model_name=args.clip_model)
    return ImageManager(store=store, embedder=embedder)


def cmd_index_papers(args: argparse.Namespace) -> int:
    manager = _build_paper_manager(args)
    stats = manager.index_directory(Path(args.dir_path), recursive=not args.no_recursive)
    print(f"[index_papers] Directory      : {Path(args.dir_path).resolve()}")
    print(f"[index_papers] PDFs found     : {stats['total_found']}")
    print(f"[index_papers] Indexed files  : {stats['indexed_files']}")
    print(f"[index_papers] Indexed chunks : {stats['indexed_chunks']}")
    print(f"[index_papers] Skipped files  : {stats['skipped_files']}")
    print(f"[index_papers] Total DB chunks: {stats['store_count']}")
    return 0


def cmd_index_images(args: argparse.Namespace) -> int:
    manager = _build_image_manager(args)
    stats = manager.index_directory(Path(args.dir_path), recursive=not args.no_recursive)
    print(f"[index_images] Directory       : {Path(args.dir_path).resolve()}")
    print(f"[index_images] Images found    : {stats['total_found']}")
    print(f"[index_images] Indexed images  : {stats['indexed_images']}")
    print(f"[index_images] Skipped images  : {stats['skipped_images']}")
    print(f"[index_images] Total DB images : {stats['store_count']}")
    return 0


def cmd_add_paper(args: argparse.Namespace) -> int:
    manager = _build_paper_manager(args)
    result = manager.add_paper(
        pdf_path=Path(args.path),
        topics=args.topics,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        copy_file=args.copy,
        dry_run=args.dry_run,
    )
    action = "PREVIEW" if args.dry_run else ("COPIED" if args.copy else ("MOVED" if result.moved else "IN-PLACE"))
    print(f"[add_paper] File       : {result.source_path.name}")
    print(f"[add_paper] Topic      : {result.topic} (score={result.confidence:.4f})")
    print(f"[add_paper] Action     : {action}")
    print(f"[add_paper] Destination: {result.destination_path}")
    scores_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(result.all_scores.items(), key=lambda kv: -kv[1]))
    print(f"[add_paper] All scores : {scores_str}")
    return 0


def cmd_organize_papers(args: argparse.Namespace) -> int:
    manager = _build_paper_manager(args)
    results = manager.organize_papers(
        dir_path=Path(args.dir_path),
        topics=args.topics,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        copy_file=args.copy,
        dry_run=args.dry_run,
    )
    if not results:
        print(f"[organize_papers] No top-level PDF files found in {Path(args.dir_path).resolve()}")
        return 0

    counts: dict[str, int] = {}
    mode_label = " (DRY RUN)" if args.dry_run else ""
    print(f"[organize_papers] Processed {len(results)} paper(s){mode_label}:")
    for res in results:
        counts[res.topic] = counts.get(res.topic, 0) + 1
        print(f"  - {res.source_path.name} -> {res.topic}/ (score={res.confidence:.4f})")

    print("\n[organize_papers] Summary by topic:")
    for topic, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  * {topic}: {count} file(s)")
    return 0


def cmd_search_paper(args: argparse.Namespace) -> int:
    manager = _build_paper_manager(args)
    hits = manager.search(args.query, top_k=args.top_k)
    if not hits:
        print(f"[search_paper] No matches found for: {args.query!r}")
        return 0

    if args.files_only:
        for hit in hits:
            print(hit.path)
        return 0

    print(f"[search_paper] Query: {args.query!r} (top {len(hits)} result(s))\n")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit.filename}  [score={hit.score:.4f}, page={hit.page}]")
        print(f"   Path   : {hit.path}")
        print(f"   Snippet: {hit.snippet}\n")
    return 0


def cmd_search_image(args: argparse.Namespace) -> int:
    manager = _build_image_manager(args)
    hits = manager.search(args.query, top_k=args.top_k)
    if not hits:
        print(f"[search_image] No matches found for: {args.query!r}")
        return 0

    if args.files_only:
        for hit in hits:
            print(hit.path)
        return 0

    print(f"[search_image] Query: {args.query!r} (top {len(hits)} result(s))\n")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit.filename}  [score={hit.score:.4f}]")
        print(f"   Path: {hit.path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local Multimodal AI Agent — Semantic paper & image library manager.",
    )
    parser.add_argument(
        "--db-dir",
        default=str(DEFAULT_DB_DIR),
        help=f"Path to persistent vector database directory (default: {DEFAULT_DB_DIR})",
    )
    parser.add_argument(
        "--backend",
        choices=["st", "lite"],
        default="st",
        help="Embedding/DB backend: 'st' = SentenceTransformers+CLIP+ChromaDB (default), 'lite' = offline smoke-test mode.",
    )
    parser.add_argument(
        "--text-model",
        default=TEXT_MODEL_NAME,
        help=f"SentenceTransformers text model name (default: {TEXT_MODEL_NAME})",
    )
    parser.add_argument(
        "--clip-model",
        default=CLIP_MODEL_NAME,
        help=f"CLIP multimodal model name (default: {CLIP_MODEL_NAME})",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # index_papers
    p_idx_papers = subparsers.add_parser("index_papers", help="Index all PDF papers in a directory.")
    p_idx_papers.add_argument("dir_path", help="Directory containing PDF papers.")
    p_idx_papers.add_argument("--no-recursive", action="store_true", help="Only scan top-level directory.")
    p_idx_papers.set_defaults(func=cmd_index_papers)

    # index_images
    p_idx_images = subparsers.add_parser("index_images", help="Index all images in a directory.")
    p_idx_images.add_argument("dir_path", help="Directory containing image files.")
    p_idx_images.add_argument("--no-recursive", action="store_true", help="Only scan top-level directory.")
    p_idx_images.set_defaults(func=cmd_index_images)

    # add_paper
    p_add_paper = subparsers.add_parser("add_paper", help="Classify, organize, and index a single PDF paper.")
    p_add_paper.add_argument("path", help="Path to the PDF paper.")
    p_add_paper.add_argument("--topics", required=True, help='Comma-separated topics, e.g. "CV,NLP,RL".')
    p_add_paper.add_argument("--output-dir", default=None, help="Root folder for topic subfolders (default: paper's parent).")
    p_add_paper.add_argument("--copy", action="store_true", help="Copy file instead of moving it.")
    p_add_paper.add_argument("--dry-run", action="store_true", help="Preview classification without moving files.")
    p_add_paper.set_defaults(func=cmd_add_paper)

    # organize_papers
    p_org = subparsers.add_parser("organize_papers", help="Batch-classify and archive all PDFs in a folder.")
    p_org.add_argument("dir_path", help="Directory containing unorganized PDF files.")
    p_org.add_argument("--topics", required=True, help='Comma-separated topics, e.g. "CV,NLP,RL".')
    p_org.add_argument("--output-dir", default=None, help="Root folder for topic subfolders (default: dir_path).")
    p_org.add_argument("--copy", action="store_true", help="Copy files instead of moving them.")
    p_org.add_argument("--dry-run", action="store_true", help="Preview classification without moving files.")
    p_org.set_defaults(func=cmd_organize_papers)

    # search_paper
    p_sp = subparsers.add_parser("search_paper", help="Semantically search indexed papers.")
    p_sp.add_argument("query", help="Natural language search query.")
    p_sp.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Number of results to return (default: {DEFAULT_TOP_K}).")
    p_sp.add_argument("--files-only", action="store_true", help="Print only matching file paths.")
    p_sp.set_defaults(func=cmd_search_paper)

    # search_image
    p_si = subparsers.add_parser("search_image", help="Search local images with natural language (text-to-image).")
    p_si.add_argument("query", help="Natural language image description.")
    p_si.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Number of results to return (default: {DEFAULT_TOP_K}).")
    p_si.add_argument("--files-only", action="store_true", help="Print only matching file paths.")
    p_si.set_defaults(func=cmd_search_image)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
