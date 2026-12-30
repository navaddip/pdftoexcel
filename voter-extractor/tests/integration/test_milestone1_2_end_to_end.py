"""Integration test for Milestone 1 & 2 pipeline + Milestone 3 preparation interfaces."""

import tempfile
import unittest
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw

from app.services.milestone1_2_runner import run_milestone1_and_2
from src.layout.contracts import LayoutDetectorInterface
from src.models import PageCategory
from src.segmentation.contracts import CardSegmenterInterface


class _DummyLayoutDetector(LayoutDetectorInterface):
    def analyze_page_layout(self, preprocessed_image_path: str, page_number: int):
        return super().analyze_page_layout(preprocessed_image_path, page_number)


class _DummyCardSegmenter(CardSegmenterInterface):
    def detect_cards(self, preprocessed_image_path: str, coordinate_transform_json: str):
        return super().detect_cards(preprocessed_image_path, coordinate_transform_json)


class TestMilestone1And2EndToEnd(unittest.TestCase):
    def test_end_to_end_pipeline_produces_all_milestone_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pdf_path = tmp_dir / "synthetic_roll.pdf"
            grid_png = tmp_dir / "grid.png"
            im = Image.new("RGB", (1000, 1400), "white")
            draw = ImageDraw.Draw(im)
            for r in range(3):
                for c in range(3):
                    x0, y0 = 60 + c * 300, 160 + r * 180
                    draw.rectangle([x0, y0, x0 + 260, y0 + 130], outline="black", width=3)
                    draw.rectangle([x0 + 20, y0 + 35, x0 + 180, y0 + 48], fill="black")
            im.save(grid_png)

            doc = pymupdf.open()
            p1 = doc.new_page(width=595, height=842)
            p1.insert_text((40, 60), "ELECTORAL ROLL 2024\nDetails of Revision\nYear of Revision 2024\nPolling station details")
            p2 = doc.new_page(width=595, height=842)
            p2.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(grid_png))
            p2.insert_text((40, 35), "Section No and Name 1-Test\nName: ABC\nFathers Name: DEF\nPhoto Available")
            p3 = doc.new_page(width=595, height=842)
            p3.insert_text((40, 60), "SUMMARY OF ELECTORS\nNUMBER OF MODIFICATIONS\nNet Elector in this Roll: 9")
            doc.save(str(pdf_path))
            doc.close()

            res = run_milestone1_and_2(
                pdf_path=pdf_path,
                output_base=tmp_dir / "output",
                intermediate_base=tmp_dir / "intermediate",
                preview_dpi=120,
                standard_dpi=150,
            )

            inv = res["inventory"]
            self.assertEqual(inv.page_count, 3)
            self.assertEqual(inv.pages[0].page_category, PageCategory.COVER_METADATA)
            self.assertEqual(inv.pages[1].page_category, PageCategory.MAIN_ROLL)
            self.assertEqual(inv.pages[2].page_category, PageCategory.SUMMARY)

            self.assertTrue(res["inventory_files"]["csv"].exists())
            self.assertTrue(res["inventory_files"]["json"].exists())
            self.assertTrue(Path(res["milestone2_report"].html_report_path).exists())
            self.assertTrue(Path(res["milestone2_report"].metadata_json_path).exists())
            for pg_eval in res["milestone2_report"].pages_evaluated:
                self.assertTrue(Path(pg_eval.comparison_strip_path).exists())
                self.assertTrue(Path(pg_eval.zoom_crop_strip_path).exists())

    def test_milestone3_contracts_not_implemented_yet(self):
        with self.assertRaises(NotImplementedError):
            _DummyLayoutDetector().analyze_page_layout("x.png", 1)
        with self.assertRaises(NotImplementedError):
            _DummyCardSegmenter().detect_cards("x.png", "{}")


if __name__ == "__main__":
    unittest.main()
