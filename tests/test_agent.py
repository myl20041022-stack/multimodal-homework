"""End-to-end smoke tests for Local Multimodal AI Agent (offline lite backend)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PY = PROJECT_ROOT / "main.py"


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf(path: Path, title: str, body: str) -> None:
    """Write a small text PDF using only the standard library (no reportlab needed)."""
    lines = [title, *body.split("\n")]
    pages = [lines[i : i + 44] for i in range(0, len(lines), 44)]
    font_id = 3
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for index, page_lines in enumerate(pages):
        page_id = 4 + 2 * index
        kids.append(f"{page_id} 0 R")
        stream = [b"BT", b"/F1 11 Tf", b"50 760 Td", b"15 TL"]
        for line in page_lines:
            stream.append(f"({_pdf_escape(line.encode('ascii', 'replace').decode('ascii'))}) Tj T*".encode("ascii"))
        stream.append(b"ET")
        content = b"\n".join(stream)
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {page_id + 1} 0 R >>".encode("ascii"))
        objects.append(f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode("ascii")
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body_bytes in enumerate(objects, start=1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode("ascii") + body_bytes + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    data.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    path.write_bytes(data)


def _make_image(path: Path, color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (64, 64), color=color)
    img.save(path)


def _run_cli(db_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(MAIN_PY), "--db-dir", str(db_dir), "--backend", "lite", *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=True)


class TestLocalMultimodalAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_dir = self.root / "db"
        self.papers_dir = self.root / "papers"
        self.images_dir = self.root / "images"
        self.papers_dir.mkdir()
        self.images_dir.mkdir()

        _make_pdf(
            self.papers_dir / "transformer.pdf",
            "Attention Is All You Need",
            "The Transformer core architecture relies entirely on self-attention mechanisms.\n"
            "Multi-head attention and positional encoding replace recurrent layers in NLP.",
        )
        _make_pdf(
            self.papers_dir / "resnet.pdf",
            "Deep Residual Learning for Image Recognition",
            "Residual neural networks CNN improve image classification and object detection.\n"
            "Computer vision benchmarks show lower training error with skip connections.",
        )
        _make_pdf(
            self.papers_dir / "ppo.pdf",
            "Proximal Policy Optimization Algorithms",
            "Reinforcement learning agent training with policy gradient and reward clipping.\n"
            "Actor-critic methods optimize the value function on Atari games.",
        )

        _make_image(self.images_dir / "sunset_by_the_sea.jpg", (240, 120, 60))
        _make_image(self.images_dir / "cute_cat_on_couch.png", (180, 170, 160))
        _make_image(self.images_dir / "snowy_mountain_peak.jpg", (220, 230, 245))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _paper_index_size(self) -> int:
        meta = self.db_dir / "papers_meta.json"
        return len(__import__("json").loads(meta.read_text(encoding="utf-8"))) if meta.exists() else 0

    def test_full_cli_workflow(self) -> None:
        # 1. index_papers
        res = _run_cli(self.db_dir, "index_papers", str(self.papers_dir))
        self.assertIn("Indexed files  : 3", res.stdout)

        # 2. search_paper (full output + --files-only)
        res = _run_cli(self.db_dir, "search_paper", "Transformer core architecture", "--top-k", "2")
        self.assertIn("transformer.pdf", res.stdout)
        self.assertIn("page=1", res.stdout)

        res_files = _run_cli(self.db_dir, "search_paper", "object detection", "--top-k", "1", "--files-only")
        self.assertTrue(res_files.stdout.strip().endswith("resnet.pdf"))

        # 3. index_images + search_image
        res = _run_cli(self.db_dir, "index_images", str(self.images_dir))
        self.assertIn("Indexed images  : 3", res.stdout)

        res_img = _run_cli(self.db_dir, "search_image", "sunset by the sea", "--top-k", "1")
        self.assertIn("sunset_by_the_sea.jpg", res_img.stdout)

        # 4. add_paper (single classification & move)
        extra_pdf = self.root / "new_yolo.pdf"
        _make_pdf(
            extra_pdf,
            "You Only Look Once",
            "Unified real-time object detection for computer vision image recognition.",
        )
        res_add = _run_cli(
            self.db_dir,
            "add_paper",
            str(extra_pdf),
            "--topics",
            "CV,NLP,RL",
            "--output-dir",
            str(self.root / "sorted_single"),
        )
        self.assertIn("Topic      : CV", res_add.stdout)
        self.assertTrue((self.root / "sorted_single" / "CV" / "new_yolo.pdf").exists())
        self.assertFalse(extra_pdf.exists())

        # 5. organize_papers (dry-run then real move)
        res_dry = _run_cli(
            self.db_dir,
            "organize_papers",
            str(self.papers_dir),
            "--topics",
            "CV,NLP,RL",
            "--dry-run",
        )
        self.assertIn("DRY RUN", res_dry.stdout)
        self.assertTrue((self.papers_dir / "transformer.pdf").exists())

        res_org = _run_cli(
            self.db_dir,
            "organize_papers",
            str(self.papers_dir),
            "--topics",
            "CV,NLP,RL",
        )
        self.assertIn("Processed 3 paper(s):", res_org.stdout)
        self.assertTrue((self.papers_dir / "NLP" / "transformer.pdf").exists())
        self.assertTrue((self.papers_dir / "CV" / "resnet.pdf").exists())
        self.assertTrue((self.papers_dir / "RL" / "ppo.pdf").exists())

    def test_add_paper_copy_and_dry_run_keep_source(self) -> None:
        source = self.root / "new_vision.pdf"
        _make_pdf(source, "An Image is Worth 16x16 Words", "Abstract\nComputer vision and image recognition with a vision transformer.")
        original = source.read_bytes()
        dry = _run_cli(self.db_dir, "add_paper", str(source), "--topics", "CV,NLP,RL", "--dry-run")
        self.assertIn("Action     : PREVIEW", dry.stdout)
        self.assertEqual(source.read_bytes(), original)

        copied = _run_cli(self.db_dir, "add_paper", str(source), "--topics", "CV,NLP,RL", "--output-dir", str(self.root / "single_copy"), "--copy")
        self.assertIn("Action     : COPIED", copied.stdout)
        self.assertTrue((self.root / "single_copy" / "CV" / "new_vision.pdf").exists())
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(self._paper_index_size(), 0)

        # Copying into the same topic folder must not overwrite the source or add an index duplicate.
        same_dir = _run_cli(self.db_dir, "add_paper", str(source), "--topics", "CV,NLP,RL", "--copy")
        self.assertIn("Action     : COPIED", same_dir.stdout)
        self.assertEqual(len(list((source.parent / "CV").glob("new_vision*.pdf"))), 1)
        self.assertIn(str(source.parent / "CV"), same_dir.stdout)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(self._paper_index_size(), 0)

    def test_batch_copy_preserves_source_and_handles_collisions(self) -> None:
        root = self.root / "copied_papers"
        root.mkdir()
        (root / "same.pdf").write_bytes((self.papers_dir / "transformer.pdf").read_bytes())
        out = self.root / "archived_copy"
        _run_cli(self.db_dir, "organize_papers", str(root), "--topics", "CV,NLP,RL", "--output-dir", str(out), "--copy")
        _run_cli(self.db_dir, "organize_papers", str(root), "--topics", "CV,NLP,RL", "--output-dir", str(out), "--copy")
        self.assertTrue((root / "same.pdf").exists())
        nlp = out / "NLP"
        self.assertTrue((nlp / "same.pdf").exists())
        self.assertTrue((nlp / "same_1.pdf").exists())
        self.assertEqual(self._paper_index_size(), 0)

    def test_empty_and_invalid_inputs_are_reported(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        self.assertIn("No matches found", _run_cli(self.db_dir, "search_paper", "anything").stdout)
        self.assertIn("No matches found", _run_cli(self.db_dir, "search_image", "anything").stdout)
        self.assertIn("No top-level PDF", _run_cli(self.db_dir, "organize_papers", str(empty), "--topics", "CV,NLP").stdout)
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            _run_cli(self.db_dir, "index_papers", str(self.root / "missing_directory"))
        self.assertIn("Directory not found", caught.exception.stderr)
        broken = self.root / "broken.pdf"
        broken.write_bytes(b"not a pdf")
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            _run_cli(self.db_dir, "add_paper", str(broken), "--topics", "CV,NLP")
        self.assertIn("[ERROR]", caught.exception.stderr)
        self.assertTrue(broken.exists())

    def test_pdf_pages_chunk_overlap_and_abstract_extraction(self) -> None:
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.pdf_utils import chunk_pdf, extract_classification_text
        from src.paper_manager import PaperManager

        doc = self.root / "long_paper.pdf"
        _make_pdf(doc, "Title of the Paper", "Abstract\n" + ("sentence about language models " * 8) + "\n1 Introduction\n" + "\n".join(f"Body line {i}" for i in range(120)))
        chunks = chunk_pdf(doc, chunk_size=100, chunk_overlap=20)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.text) <= 100 for c in chunks))
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        self.assertIn("1 Introduction", extract_classification_text(doc))

        class FakeEmbedder:
            def encode_texts(self, texts):
                import numpy as np
                rows = []
                for text in texts:
                    lowered = text.lower()
                    rows.append([1.0 if any(word in lowered for word in ("vision", "image", "object detection")) else 0.0, 1.0 if any(word in lowered for word in ("language", "text")) else 0.0, 0.01, 0.0])
                return np.asarray(rows, dtype=np.float32)

        manager = PaperManager(store=None, embedder=FakeEmbedder())
        topic, confidence, scores = manager.classify_paper(doc, "CV,NLP,CustomTopic")
        self.assertEqual(set(scores), {"CV", "NLP", "CustomTopic"})
        self.assertEqual(topic, "NLP")
        self.assertEqual(confidence, scores[topic])
        self.assertTrue(all(isinstance(score, float) for score in scores.values()))
        with self.assertRaises(ValueError):
            manager.classify_paper(doc, " , ")

    def test_search_expands_window_for_dominant_paper(self) -> None:
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.paper_manager import PaperManager

        class FakeEmbedder:
            def encode_texts(self, texts):
                import numpy as np
                return np.ones((len(texts), 3), dtype=np.float32)

        class FakeStore:
            def count(self):
                return 120

            def query(self, query_vec, top_k=5):
                from src.vector_store import SearchHit
                # One paper owns the first 25 chunks; the next paper must still be returned.
                docs = ["dominant"] * 25 + ["other"] * 95
                return [SearchHit(str(i), 1.0 - i * 0.001, docs[i], {"path": f"{docs[i]}.pdf", "filename": f"{docs[i]}.pdf", "page": 1}) for i in range(min(top_k, len(docs)))]

        manager = PaperManager(store=FakeStore(), embedder=FakeEmbedder())
        results = manager.search("anything", top_k=2)
        self.assertEqual([r.filename for r in results], ["dominant.pdf", "other.pdf"])
        self.assertEqual(manager.search(" ", top_k=2), [])
        self.assertEqual(manager.search("anything", top_k=0), [])


if __name__ == "__main__":
    unittest.main()
