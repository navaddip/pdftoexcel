"""Unit tests for Milestone 2 image preprocessing, deskewing, and coordinate transforms."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from src.models import PreprocessingProfileConfig, PreprocessingStepConfig
from src.preprocessing.pipeline import ImagePreprocessor


class TestPreprocessingAndCoordinates(unittest.TestCase):
    def setUp(self):
        self.pre = ImagePreprocessor()

    def test_original_image_preserved_unmodified(self):
        src = Image.new("RGB", (600, 800), (240, 240, 240))
        draw = ImageDraw.Draw(src)
        draw.rectangle([50, 80, 550, 120], fill=(20, 20, 20))
        orig_bytes = src.tobytes()

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "faint.png"
            out_im, res = self.pre.apply_profile(
                src,
                profile_name="faint_text",
                output_path=out_png,
                source_render_dpi=300.0,
            )
            self.assertTrue(out_png.exists())
            self.assertEqual(src.tobytes(), orig_bytes)
            self.assertEqual(src.mode, "RGB")
            self.assertEqual(out_im.mode, "L")
            self.assertGreaterEqual(res.quality_metrics.rms_contrast, 0.0)

    def test_all_configured_profiles_run_cleanly(self):
        src = Image.new("RGB", (400, 500), "white")
        draw = ImageDraw.Draw(src)
        for y in range(60, 420, 45):
            draw.rectangle([40, y, 360, y + 12], fill="black")

        for prof_name in self.pre.list_profiles():
            out_im, res = self.pre.apply_profile(
                src,
                profile_name=prof_name,
                source_render_dpi=150.0,
                source_embedded_dpi=150.0,
            )
            self.assertEqual(res.profile_name, prof_name)
            self.assertGreater(out_im.width, 0)
            self.assertGreater(out_im.height, 0)

    def test_deskew_and_inverse_coordinate_mapping(self):
        # Create crisp horizontal bars rotated by -3.0 degrees around center
        base = Image.new("RGB", (800, 1000), "white")
        draw = ImageDraw.Draw(base)
        for y in range(150, 850, 70):
            draw.rectangle([100, y, 700, y + 10], fill="black")
        # Known target rectangle before skew (x=180, y=220, w=200, h=40)
        draw.rectangle([180, 220, 380, 260], fill="black")

        skewed = base.rotate(3.0, resample=Image.Resampling.BICUBIC, fillcolor="white")
        deskew_prof = PreprocessingProfileConfig(
            name="test_deskew",
            steps=[
                PreprocessingStepConfig(op="grayscale"),
                PreprocessingStepConfig(op="deskew", params={"max_angle_deg": 10.0}),
            ],
        )

        out_im, res = self.pre.apply_profile(
            skewed,
            profile_name="test_deskew",
            custom_profile=deskew_prof,
            source_render_dpi=300.0,
        )
        # Forward-map a corner from skewed -> deskewed, then map back -> must recover original point!
        pt_fwd = res.coordinate_transform.map_point_to_target(250.0, 300.0)
        pt_back = res.coordinate_transform.map_point_to_source(pt_fwd[0], pt_fwd[1])
        self.assertAlmostEqual(pt_back[0], 250.0, delta=0.5)
        self.assertAlmostEqual(pt_back[1], 300.0, delta=0.5)
        # Residual skew after correction should be near zero
        self.assertLess(abs(res.quality_metrics.estimated_skew_deg), 1.0)
        self.assertNotEqual(out_im.width, 0)

    def test_rotation_90_and_upscale_coordinate_inverse(self):
        src = Image.new("RGB", (300, 500), "white")
        prof = PreprocessingProfileConfig(
            name="rot_upscale",
            steps=[
                PreprocessingStepConfig(op="grayscale"),
                PreprocessingStepConfig(op="rotate_90", params={"angle_deg": 90}),
                PreprocessingStepConfig(op="upscale_if_justified", params={"target_dpi": 300, "max_scale": 2.0}),
            ],
        )
        out_im, res = self.pre.apply_profile(
            src,
            profile_name="rot_upscale",
            custom_profile=prof,
            source_render_dpi=150.0,
            source_embedded_dpi=150.0,
        )
        # 300x500 rotated 90 deg -> 500x300, scaled 2x -> 1000x600
        self.assertEqual(out_im.size, (1000, 600))
        ct = res.coordinate_transform
        self.assertEqual(ct.rotation_deg, 90)
        self.assertAlmostEqual(ct.scale_x, 2.0, delta=0.05)

        src_pt = ct.map_point_to_source(*ct.map_point_to_target(120.0, 240.0))
        self.assertAlmostEqual(src_pt[0], 120.0, delta=0.5)
        self.assertAlmostEqual(src_pt[1], 240.0, delta=0.5)

    def test_upscale_skipped_when_render_dpi_already_at_target(self):
        src = Image.new("RGB", (600, 800), "white")
        out_im, res = self.pre.apply_profile(
            src,
            profile_name="low_res_scan",
            source_render_dpi=300.0,
            source_embedded_dpi=150.0,
        )
        # Should NOT blindly scale 300 DPI up to 600 DPI
        self.assertEqual(out_im.size, (600, 800))
        self.assertTrue(any("Skipped upscale" in n for n in res.notes))


if __name__ == "__main__":
    unittest.main()
