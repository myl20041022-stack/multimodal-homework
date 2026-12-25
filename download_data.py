#!/usr/bin/env python3
"""Helper script to download the 50 reference papers and COCO128 image dataset."""

from __future__ import annotations

import argparse
import http.client
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
DOWNLOAD_TIMEOUT = 90
DOWNLOAD_ATTEMPTS = 6

PAPERS: List[Tuple[str, str]] = [
    ("Deep Residual Learning for Image Recognition", "1512.03385"),
    ("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "2010.11929"),
    ("You Only Look Once: Unified, Real-Time Object Detection", "1506.02640"),
    ("End-to-End Object Detection with Transformers", "2005.12872"),
    ("Mask R-CNN", "1703.06870"),
    ("Masked Autoencoders Are Scalable Vision Learners", "2111.06377"),
    ("DINOv2: Learning Robust Visual Features without Supervision", "2304.07193"),
    ("DINOv3", "2508.10104"),
    ("Segment Anything", "2304.02643"),
    ("SAM 3: Segment Anything with Concepts", "2511.16719"),
    ("Attention Is All You Need", "1706.03762"),
    ("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "1810.04805"),
    ("Language Models are Few-Shot Learners", "2005.14165"),
    ("Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", "1908.10084"),
    ("Dense Passage Retrieval for Open-Domain Question Answering", "2004.04906"),
    ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "2005.11401"),
    ("The Llama 3 Herd of Models", "2407.21783"),
    ("DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", "2501.12948"),
    ("Qwen3 Technical Report", "2505.09388"),
    ("DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", "2606.19348"),
    ("Learning Transferable Visual Models From Natural Language Supervision", "2103.00020"),
    ("BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation", "2201.12086"),
    ("BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models", "2301.12597"),
    ("Flamingo: a Visual Language Model for Few-Shot Learning", "2204.14198"),
    ("Visual Instruction Tuning", "2304.08485"),
    ("Sigmoid Loss for Language Image Pre-Training", "2303.15343"),
    ("Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks", "2311.06242"),
    ("GPT-4 Technical Report", "2303.08774"),
    ("SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features", "2502.14786"),
    ("Qwen3-VL Technical Report", "2511.21631"),
    ("Auto-Encoding Variational Bayes", "1312.6114"),
    ("Generative Adversarial Networks", "1406.2661"),
    ("Denoising Diffusion Probabilistic Models", "2006.11239"),
    ("Denoising Diffusion Implicit Models", "2010.02502"),
    ("High-Resolution Image Synthesis with Latent Diffusion Models", "2112.10752"),
    ("Scalable Diffusion Models with Transformers", "2212.09748"),
    ("Flow Matching for Generative Modeling", "2210.02747"),
    ("Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", "2209.03003"),
    ("Wan: Open and Advanced Large-Scale Video Generative Models", "2503.20314"),
    ("Mage-Flow: An Efficient Native-Resolution Foundation Model for Image Generation and Editing", "2607.19064"),
    ("Playing Atari with Deep Reinforcement Learning", "1312.5602"),
    ("Proximal Policy Optimization Algorithms", "1707.06347"),
    ("Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", "1801.01290"),
    ("World Models", "1803.10122"),
    ("RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control", "2307.15818"),
    ("OpenVLA: An Open-Source Vision-Language-Action Model", "2406.09246"),
    ("pi0: A Vision-Language-Action Flow Model for General Robot Control", "2410.24164"),
    ("V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", "2506.09985"),
    ("V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning", "2603.14482"),
    ("Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments", "2605.30280"),
]


def _slugify(title: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")
    return cleaned[:max_len]


def _download_file(url: str, dest: Path, timeout: int = 60) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (LocalMultimodalAIAgent/1.0)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)


def _download_pdf(url: str, dest: Path, attempts: int = DOWNLOAD_ATTEMPTS) -> None:
    """Resume partial transfers into a .part file and validate before publishing."""
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0 (LocalMultimodalAIAgent/1.0)"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp:
                expected = resp.headers.get("Content-Length")
                if offset and resp.status != 206:
                    offset = 0
                written = 0
                with part.open("ab" if offset else "wb") as out:
                    while True:
                        chunk = resp.read(131072)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                if expected is not None and written != int(expected):
                    raise ValueError(f"incomplete body: {written}/{expected} bytes")
            with part.open("rb") as fh:
                if fh.read(5) != b"%PDF-":
                    raise ValueError("response is not a PDF")
            pages = len(PdfReader(str(part)).pages)
            if pages == 0:
                raise ValueError("PDF contains no pages")
            part.replace(dest)
            return
        except Exception as exc:
            print(f"  [retry {attempt}/{attempts}] {dest.name}: {type(exc).__name__}: {exc}")
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                part.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"Download failed after {attempts} attempts: {url}")


def download_papers(out_dir: Path, limit: int | None = None, delay: float = 1.0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = PAPERS[:limit] if limit else PAPERS
    ok = 0
    skipped = 0
    failed = 0

    for idx, (title, arxiv_id) in enumerate(items, start=1):
        filename = f"{arxiv_id}_{_slugify(title)}.pdf"
        dest = out_dir / filename
        if dest.exists() and dest.stat().st_size > 1024:
            try:
                with dest.open("rb") as fh:
                    if fh.read(5) == b"%PDF-" and len(PdfReader(str(dest)).pages) > 0:
                        print(f"[{idx}/{len(items)}] SKIP (valid PDF exists): {filename}")
                        skipped += 1
                        continue
            except Exception as exc:
                print(f"[{idx}/{len(items)}] Existing PDF is incomplete ({type(exc).__name__}); downloading again")
            backup = dest.with_name(dest.name + ".incomplete")
            if not backup.exists():
                dest.replace(backup)
            else:
                dest.unlink()
        else:
            part = dest.with_name(dest.name + ".part")
            if part.exists() and part.stat().st_size == 0:
                part.unlink()

        url = f"https://arxiv.org/pdf/{arxiv_id}"
        print(f"[{idx}/{len(items)}] Downloading {url} -> {filename}")
        try:
            _download_pdf(url, dest)
            ok += 1
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            print(f"  [WARN] Failed ({arxiv_id}): {exc}")
            failed += 1

    print(f"\nPapers summary: downloaded={ok}, skipped={skipped}, failed={failed}")


def download_coco128(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "coco128.zip"
    extract_marker = data_dir / "coco128" / "images" / "train2017"
    if extract_marker.is_dir() and any(extract_marker.iterdir()):
        print(f"[COCO128] Already extracted at {extract_marker}")
        return

    if not zip_path.exists():
        print(f"[COCO128] Downloading {COCO128_URL} ...")
        _download_file(COCO128_URL, zip_path, timeout=120)

    print(f"[COCO128] Extracting to {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    print(f"[COCO128] Ready at {extract_marker}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download reference papers and COCO128 dataset.")
    parser.add_argument("--data-dir", default="./data", help="Root directory for datasets (default: ./data).")
    parser.add_argument("--papers-only", action="store_true", help="Only download papers.")
    parser.add_argument("--images-only", action="store_true", help="Only download COCO128 images.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of papers to download (e.g. 5 for testing).")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to sleep between arXiv requests.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not args.images_only:
        download_papers(data_dir / "papers", limit=args.limit, delay=args.delay)
    if not args.papers_only:
        download_coco128(data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
