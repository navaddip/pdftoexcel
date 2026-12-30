"""Unit tests for Milestone 1 PDF inspection and content/geometry-driven page classification."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw

from app.config import PACKAGE_ROOT
from src.classification.page_classifier import PageClassifier
from src.ingestion.pdf_inspector import PDFInspectionError, PDFInspector
from src.models import PageCategory, PageOriginType, TextExtractionStatus


def _draw_card_grid_pil(w: int = 1200, h: int = 1600, rows: int = 4, cols: int = 3) -> Image.Image:
    im = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(im)
    cw, ch = 330, 150
    for r in range(rows):
        for c in range(cols):
            x0 = 60 + c * 370
            y0 = 160 + r * 180
            draw.rectangle([x0, y0, x0 + cw, y0 + ch], outline="black", width=3)
            draw.rectangle([x0 + 20, y0 + 40, x0 + 220, y0 + 55], fill="black")
    return im


def _draw_color_map_pil(w: int = 800, h: int = 1000) -> Image.Image:
    im = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(im)
    draw.rectangle([60, 100, 740, 460], fill=(70, 160, 90), outline="black")
    draw.rectangle([60, 520, 740, 900], fill=(65, 130, 210), outline="black")
    return im


class TestPDFInspectorAndClassifier(unittest.TestCase):
    def setUp(self):
        self.inspector = PDFInspector()
        self.classifier = PageClassifier()

    def test_missing_or_corrupt_pdf_raises_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrupt.pdf"
            bad.write_bytes(b"NOT A VALID PDF FILE")
            with self.assertRaises(PDFInspectionError):
                self.inspector.inspect_document(bad)
            with self.assertRaises(PDFInspectionError):
                self.inspector.inspect_document(Path(tmp) / "missing.pdf")

    def test_shuffled_page_numbers_classified_without_hardcoding(self):
        """Put Summary on P1, Cover on P2, Additions on P3, Main Roll on P4, Map on P5, Blank on P6."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pdf_path = tmp_dir / "shuffled_roll.pdf"
            grid_png = tmp_dir / "grid.png"
            map_png = tmp_dir / "map.png"
            _draw_card_grid_pil().save(grid_png)
            _draw_color_map_pil().save(map_png)

            doc = pymupdf.open()

            # Page 1: Summary (NOT hardcoded page 34!)
            p1 = doc.new_page(width=595, height=842)
            p1.insert_text((40, 60), "SUMMARY OF ELECTORS\nNUMBER OF MODIFICATIONS\nNet Elector in this Roll: 120\n1- List of Additions 10\n2- List of Deletions 2")

            # Page 2: Cover Metadata (NOT hardcoded page 1!)
            p2 = doc.new_page(width=595, height=842)
            p2.insert_text((40, 60), "ELECTORAL ROLL 2024\n1. Details of Revision\nYear of Revision 2024\nQualifying Date 01-01-2024\n2. Details of part and polling area\n3. Polling station details")

            # Page 3: Additions supplement with card grid
            p3 = doc.new_page(width=595, height=842)
            p3.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(grid_png))
            p3.insert_text((40, 35), "Assembly Constituency: 171 Part No: 23\n1- List of Additions 1(27-10-2023)")

            # Page 4: Main Roll with card grid
            p4 = doc.new_page(width=595, height=842)
            p4.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(grid_png))
            p4.insert_text((40, 35), "Section No and Name 1-Test Village\nName: ABC\nFathers Name: XYZ\nHouse Number: 1-2\nPhoto Available")

            # Page 5: Color Map/Photo page (image-only)
            p5 = doc.new_page(width=595, height=842)
            p5.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(map_png))

            # Page 6: Blank page -> UNKNOWN
            doc.new_page(width=595, height=842)

            doc.save(str(pdf_path))
            doc.close()

            prev_dir = tmp_dir / "previews"
            doc_meta, metas, texts, warns = self.inspector.inspect_document(pdf_path, preview_dir=prev_dir)
            self.assertEqual(doc_meta["page_count"], 6)
            self.assertEqual(len(doc_meta["sha256"]), 64)

            inv = self.classifier.classify_document(doc_meta, metas, texts, preview_dir=prev_dir, warnings=warns)
            cats = {p.page_number: p.page_category for p in inv.pages}
            self.assertEqual(cats[1], PageCategory.SUMMARY)
            self.assertEqual(cats[2], PageCategory.COVER_METADATA)
            self.assertEqual(cats[3], PageCategory.ADDITIONS)
            self.assertEqual(cats[4], PageCategory.MAIN_ROLL)
            self.assertEqual(cats[5], PageCategory.MAP_POLLING_STATION)
            self.assertEqual(cats[6], PageCategory.UNKNOWN)
            self.assertIn(6, inv.unknown_pages)
            self.assertTrue((prev_dir / "page_001.png").exists())
            self.assertTrue((prev_dir / "page_006.png").exists())

            # Test CSV and JSON persistence
            out_files = self.classifier.save_inventory(inv, tmp_dir / "out")
            self.assertTrue(out_files["json"].exists())
            self.assertTrue(out_files["csv"].exists())
            loaded_json = json.loads(out_files["json"].read_text(encoding="utf-8"))
            self.assertEqual(len(loaded_json["pages"]), 6)
            with open(out_files["csv"], "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)

    def test_manual_override_reclassifies_unknown_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pdf_path = tmp_dir / "one_blank.pdf"
            doc = pymupdf.open()
            doc.new_page(width=595, height=842)
            doc.save(str(pdf_path))
            doc.close()

            ovr_file = tmp_dir / "overrides.json"
            ovr_file.write_text('{"1": "DELETIONS"}', encoding="utf-8")
            overrides = self.classifier.load_overrides_file(ovr_file)

            doc_meta, metas, texts, warns = self.inspector.inspect_document(pdf_path, render_previews=False)
            inv = self.classifier.classify_document(doc_meta, metas, texts, warnings=warns, overrides=overrides)
            self.assertEqual(inv.pages[0].page_category, PageCategory.DELETIONS)
            self.assertEqual(inv.pages[0].reviewer_override_category, PageCategory.DELETIONS)
            self.assertEqual(inv.unknown_pages, [])

    def test_glyphlessfont_detection_marks_ocr_overlay_unreliable(self):
        """Confirm full-page scan + GlyphLessFont metadata is marked OCR_OVERLAY_UNRELIABLE."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pdf_path = tmp_dir / "dummy.pdf"
            doc = pymupdf.open()
            doc.new_page(width=595, height=842)
            doc.save(str(pdf_path))
            doc.close()

            doc_meta, metas, _, _ = self.inspector.inspect_document(pdf_path, render_previews=False)
            m = metas[0].model_copy(
                update={
                    "native_text_char_count": 500,
                    "has_native_text": True,
                    "image_count": 1,
                    "image_coverage": 1.0,
                    "fonts_detected": ["AAAAAD+GlyphLessFont"],
                    "is_ocr_overlay_text": True,
                    "page_origin_type": PageOriginType.SCANNED_WITH_OCR_LAYER,
                    "text_extraction_status": TextExtractionStatus.OCR_OVERLAY_UNRELIABLE,
                    "grid_card_candidates_estimate": 15,
                }
            )
            entry = self.classifier.classify_page(m, full_text="Section No and Name 1\nPhoto Available")
            self.assertEqual(entry.text_extraction_status, TextExtractionStatus.OCR_OVERLAY_UNRELIABLE)
            self.assertEqual(entry.page_category, PageCategory.MAIN_ROLL)


if __name__ == "__main__":
    unittest.main()
