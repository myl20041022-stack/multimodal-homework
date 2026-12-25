"""Modular embedding backends for text and images.

Default backend (`st`):
  - Text: SentenceTransformers (`all-MiniLM-L6-v2`)
  - Image & text-to-image: CLIP via SentenceTransformers (`clip-ViT-B-32`)

Lightweight offline backend (`lite`):
  - Deterministic hashing embeddings using pure Python + NumPy so the CLI
    and unit tests can be executed without downloading PyTorch weights.
    NOT intended for real semantic accuracy in final evaluation.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import List, Protocol, Sequence

import numpy as np
from PIL import Image

from .config import CLIP_MODEL_NAME, TEXT_MODEL_NAME


class TextEmbedderProtocol(Protocol):
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        ...


class ImageEmbedderProtocol(Protocol):
    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        ...

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        ...


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


class SentenceTransformerTextEmbedder:
    """Local text embedder powered by sentence-transformers."""

    def __init__(self, model_name: str = TEXT_MODEL_NAME) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Run `pip install -r requirements.txt` first."
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)


class CLIPImageEmbedder:
    """Local multimodal image/text embedder powered by OpenAI CLIP via sentence-transformers."""

    def __init__(self, model_name: str = CLIP_MODEL_NAME) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Run `pip install -r requirements.txt` first."
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, 0), dtype=np.float32)
        images = []
        for path in image_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB").copy())
        emb = self.model.encode(
            images,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, 0), dtype=np.float32)
        emb = self.model.encode(
            list(queries),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)


def _hash_tokens(text: str, dim: int = 256) -> np.ndarray:
    """Feature-hashing bag-of-words vector for lightweight offline testing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text.lower())
    for tok in tokens:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(float(np.dot(vec, vec)))
    if norm > 0:
        vec /= norm
    return vec


class LiteTextEmbedder:
    """Deterministic offline text embedder for unit tests / smoke checks."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([_hash_tokens(t, self.dim) for t in texts], axis=0)


class LiteImageEmbedder:
    """Deterministic offline image/query embedder matching filename tokens and color stats."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows: List[np.ndarray] = []
        for path in image_paths:
            # Combine filename tokens with subtle normalized RGB mean signature
            vec = _hash_tokens(path.stem.replace("_", " ").replace("-", " "), self.dim)
            try:
                with Image.open(path) as img:
                    arr = np.asarray(img.convert("RGB").resize((16, 16)), dtype=np.float32) / 255.0
                mean_rgb = arr.mean(axis=(0, 1))
                vec[:3] += 0.1 * mean_rgb
            except Exception:
                pass
            rows.append(vec)
        return _normalize_rows(np.stack(rows, axis=0))

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([_hash_tokens(q, self.dim) for q in queries], axis=0)


def create_text_embedder(backend: str = "st", model_name: str = TEXT_MODEL_NAME) -> TextEmbedderProtocol:
    if backend == "lite":
        return LiteTextEmbedder()
    return SentenceTransformerTextEmbedder(model_name=model_name)


def create_image_embedder(backend: str = "st", model_name: str = CLIP_MODEL_NAME) -> ImageEmbedderProtocol:
    if backend == "lite":
        return LiteImageEmbedder()
    return CLIPImageEmbedder(model_name=model_name)
