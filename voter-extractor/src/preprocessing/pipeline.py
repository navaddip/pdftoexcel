"""Milestone 2: Configurable image preprocessing with invertible coordinate transforms."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image

from app.config import PREPROCESSING_CONFIG_PATH, load_json_config
from src.models import (
    CoordinateTransform,
    ImageQualityMetrics,
    PreprocessedVariantResult,
    PreprocessingProfileConfig,
    PreprocessingStepConfig,
)


class ImagePreprocessor:
    """
    Applies reproducible, configurable image preprocessing pipelines while preserving
    original images unchanged and maintaining an exact invertible affine matrix
    mapping between source and preprocessed coordinates.
    """

    def __init__(self, config_path: Path = PREPROCESSING_CONFIG_PATH):
        self.raw_cfg = load_json_config(config_path)
        self.rendering_cfg = self.raw_cfg.get("rendering", {})
        self.deskew_cfg = self.raw_cfg.get("deskew", {})
        self.profiles: Dict[str, PreprocessingProfileConfig] = {}
        for name, body in self.raw_cfg.get("profiles", {}).items():
            self.profiles[name] = PreprocessingProfileConfig(
                name=name,
                description=body.get("description", ""),
                steps=[PreprocessingStepConfig(**s) for s in body.get("steps", [])],
            )

    def list_profiles(self) -> List[str]:
        return list(self.profiles.keys())

    @staticmethod
    def _pil_to_np(img: Image.Image) -> np.ndarray:
        if img.mode == "L":
            return np.array(img)
        return np.array(img.convert("RGB"))

    @staticmethod
    def _ensure_gray(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            return arr
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def estimate_skew_angle(gray_or_rgb: np.ndarray, max_angle_deg: float = 10.0) -> float:
        """
        Estimate document skew angle (degrees) using long horizontal text/border structures.
        Positive angle means content should be rotated counter-clockwise to align horizontally.
        """
        gray = gray_or_rgb if gray_or_rgb.ndim == 2 else cv2.cvtColor(gray_or_rgb, cv2.COLOR_RGB2GRAY)
        _, inv = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        h, w = inv.shape
        # Connect words & border lines into horizontal components
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * 0.02)), 3))
        dilated = cv2.dilate(inv, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        angles: List[float] = []
        weights: List[float] = []
        for cnt in contours:
            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), angle = rect
            if rw < 10 or rh < 2:
                continue
            long_side = max(rw, rh)
            short_side = min(rw, rh)
            if long_side < w * 0.08 or long_side / max(1.0, short_side) < 3.0:
                continue
            if rw < rh:
                angle += 90.0
            while angle > 45.0:
                angle -= 90.0
            while angle < -45.0:
                angle += 90.0
            if abs(angle) <= max_angle_deg:
                angles.append(float(angle))
                weights.append(float(long_side))

        if not angles:
            return 0.0
        # Weighted median approximation using sorted weights
        pairs = sorted(zip(angles, weights), key=lambda x: x[0])
        total_w = sum(weights)
        acc = 0.0
        for ang, wt in pairs:
            acc += wt
            if acc >= total_w * 0.5:
                return round(ang, 3)
        return round(pairs[-1][0], 3)

    @staticmethod
    def compute_quality_metrics(arr: np.ndarray, estimated_skew: float = 0.0) -> ImageQualityMetrics:
        """Compute objective image sharpness, contrast, brightness, and foreground ratio."""
        h, w = arr.shape[:2]
        ch = 1 if arr.ndim == 2 else arr.shape[2]
        gray = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        rms_contrast = float(gray.std())
        mean_bright = float(gray.mean())
        _, fg = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY_INV)
        fg_ratio = float(cv2.countNonZero(fg)) / float(max(1, gray.size))
        return ImageQualityMetrics(
            width=int(w),
            height=int(h),
            channels=int(ch),
            sharpness_laplacian_var=round(lap_var, 2),
            rms_contrast=round(rms_contrast, 2),
            mean_brightness=round(mean_bright, 2),
            foreground_ink_ratio=round(fg_ratio, 4),
            estimated_skew_deg=round(float(estimated_skew), 3),
        )

    @staticmethod
    def _rotate_affine_90(arr: np.ndarray, angle_deg: int) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate by exact multiple of 90 degrees and return (rotated_arr, 3x3 affine matrix)."""
        norm_deg = angle_deg % 360
        h, w = arr.shape[:2]
        if norm_deg == 0:
            return arr, np.eye(3, dtype=np.float64)
        if norm_deg == 90:
            rot = cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
            # (x, y) -> (h - 1 - y, x)
            m = np.array([[0.0, -1.0, float(h - 1)], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            return rot, m
        if norm_deg == 180:
            rot = cv2.rotate(arr, cv2.ROTATE_180)
            m = np.array([[-1.0, 0.0, float(w - 1)], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]], dtype=np.float64)
            return rot, m
        if norm_deg == 270:
            rot = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            # (x, y) -> (y, w - 1 - x)
            m = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(w - 1)], [0.0, 0.0, 1.0]], dtype=np.float64)
            return rot, m
        raise ValueError(f"rotate_90 requires multiple of 90 degrees, got {angle_deg}")

    def apply_profile(
        self,
        source_image: Image.Image,
        profile_name: str,
        document_id: str = "doc",
        page_number: int = 1,
        source_image_path: str = "",
        output_path: Optional[Path] = None,
        source_render_dpi: float = 300.0,
        source_embedded_dpi: Optional[float] = None,
        custom_profile: Optional[PreprocessingProfileConfig] = None,
    ) -> Tuple[Image.Image, PreprocessedVariantResult]:
        """
        Execute a named (or custom) preprocessing profile on a copy of source_image,
        never mutating source_image, and tracking the full affine coordinate matrix.
        """
        if custom_profile is not None:
            profile = custom_profile
        elif profile_name in self.profiles:
            profile = self.profiles[profile_name]
        elif profile_name == "original":
            profile = PreprocessingProfileConfig(name="original", description="Unmodified rendered page", steps=[])
        else:
            raise KeyError(f"Unknown preprocessing profile: {profile_name}")

        # Always work on a clean copy so caller's source Image remains unchanged
        arr = self._pil_to_np(source_image.copy())
        src_h, src_w = arr.shape[:2]
        m_total = np.eye(3, dtype=np.float64)

        applied_ops: List[Dict[str, Any]] = []
        notes: List[str] = []
        skew_applied = 0.0
        rot_applied = 0
        min_skew = float(self.deskew_cfg.get("min_correction_angle_deg", 0.15))

        for step in profile.steps:
            op = step.op.lower()
            p = step.params

            if op == "original":
                applied_ops.append({"op": "original", "status": "applied"})

            elif op == "grayscale":
                arr = self._ensure_gray(arr)
                applied_ops.append({"op": "grayscale", "channels": 1})

            elif op == "rotate_90":
                ang = int(p.get("angle_deg", 0)) % 360
                if ang != 0:
                    arr, m_rot = self._rotate_affine_90(arr, ang)
                    m_total = m_rot @ m_total
                    rot_applied = (rot_applied + ang) % 360
                applied_ops.append({"op": "rotate_90", "angle_deg": ang})

            elif op == "deskew":
                max_ang = float(p.get("max_angle_deg", self.deskew_cfg.get("max_skew_angle_deg", 10.0)))
                est = self.estimate_skew_angle(arr, max_angle_deg=max_ang)
                if abs(est) >= min_skew:
                    h, w = arr.shape[:2]
                    center = (w / 2.0, h / 2.0)
                    m2x3 = cv2.getRotationMatrix2D(center, est, 1.0)
                    border_val = 255 if arr.ndim == 2 else (255, 255, 255)
                    arr = cv2.warpAffine(
                        arr,
                        m2x3,
                        (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=border_val,
                    )
                    m3 = np.vstack([m2x3, [0.0, 0.0, 1.0]])
                    m_total = m3 @ m_total
                    skew_applied += est
                    applied_ops.append({"op": "deskew", "angle_deg": est, "applied": True})
                else:
                    applied_ops.append({"op": "deskew", "angle_deg": est, "applied": False, "reason": "below_threshold"})

            elif op == "upscale_if_justified":
                target_dpi = float(p.get("target_dpi", 300.0))
                max_scale = float(p.get("max_scale", 2.0))
                min_native_highres = float(self.rendering_cfg.get("min_source_dpi_for_native_high_res", 250.0))
                # Only upscale when current image DPI is below target_dpi (and justified),
                # never blindly super-resolving low-DPI scans beyond 2x / target_dpi.
                if bool(p.get("force", False)) and (
                    source_embedded_dpi is None or source_embedded_dpi >= min_native_highres
                ):
                    factor = min(max_scale, float(p.get("scale", 1.5)))
                elif source_render_dpi < target_dpi * 0.95:
                    factor = min(max_scale, round(target_dpi / max(72.0, source_render_dpi), 3))
                else:
                    factor = 1.0

                if factor > 1.02:
                    h, w = arr.shape[:2]
                    nw, nh = max(1, int(round(w * factor))), max(1, int(round(h * factor)))
                    arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
                    sx = nw / float(w)
                    sy = nh / float(h)
                    m_scale = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    m_total = m_scale @ m_total
                    applied_ops.append({
                        "op": "upscale_if_justified",
                        "scale": round(sx, 4),
                        "from_dpi": source_render_dpi,
                        "target_dpi": target_dpi,
                    })
                else:
                    reason = (
                        f"render_dpi={source_render_dpi:.0f} already >= target={target_dpi:.0f}"
                        if source_embedded_dpi is None or source_embedded_dpi >= min_native_highres
                        else f"source_embedded_dpi={source_embedded_dpi:.0f} < {min_native_highres:.0f}; high-res upscale not justified"
                    )
                    applied_ops.append({"op": "upscale_if_justified", "scale": 1.0, "skipped": True, "reason": reason})
                    notes.append(f"Skipped upscale ({reason}).")

            elif op == "contrast_stretch":
                low_p = float(p.get("low_pct", 1.5))
                high_p = float(p.get("high_pct", 98.5))
                gray = self._ensure_gray(arr)
                lo_v, hi_v = np.percentile(gray, [low_p, high_p])
                if hi_v > lo_v + 1.0:
                    scaled = np.clip((gray.astype(np.float32) - lo_v) * (255.0 / (hi_v - lo_v)), 0, 255)
                    arr = scaled.astype(np.uint8)
                else:
                    arr = gray
                applied_ops.append({"op": "contrast_stretch", "low_pct": low_p, "high_pct": high_p})

            elif op == "clahe":
                clip_limit = float(p.get("clip_limit", 2.0))
                tile = tuple(p.get("tile_grid_size", [8, 8]))
                gray = self._ensure_gray(arr)
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(int(tile[0]), int(tile[1])))
                arr = clahe.apply(gray)
                applied_ops.append({"op": "clahe", "clip_limit": clip_limit, "tile_grid_size": list(tile)})

            elif op == "denoise":
                method = str(p.get("method", "bilateral")).lower()
                gray = self._ensure_gray(arr)
                if method == "median":
                    k = int(p.get("ksize", 3))
                    arr = cv2.medianBlur(gray, k)
                elif method == "nlmeans":
                    h_val = float(p.get("h", 8.0))
                    arr = cv2.fastNlMeansDenoising(gray, None, h=h_val, templateWindowSize=7, searchWindowSize=21)
                else:
                    d = int(p.get("d", 5))
                    sc = float(p.get("sigma_color", 35.0))
                    ss = float(p.get("sigma_space", 35.0))
                    arr = cv2.bilateralFilter(gray, d=d, sigmaColor=sc, sigmaSpace=ss)
                applied_ops.append({"op": "denoise", "method": method})

            elif op == "sharpen":
                amount = float(p.get("amount", 0.6))
                sigma = float(p.get("radius", 1.0))
                gray = self._ensure_gray(arr)
                blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
                arr = cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)
                applied_ops.append({"op": "sharpen", "amount": amount, "sigma": sigma})

            elif op == "adaptive_threshold":
                block_size = int(p.get("block_size", 41))
                if block_size % 2 == 0:
                    block_size += 1
                c_val = int(p.get("c_val", 18))
                gray = self._ensure_gray(arr)
                pre = cv2.GaussianBlur(gray, (3, 3), 0)
                arr = cv2.adaptiveThreshold(
                    pre, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c_val
                )
                applied_ops.append({"op": "adaptive_threshold", "block_size": block_size, "c_val": c_val})

            elif op == "otsu_threshold":
                gray = self._ensure_gray(arr)
                _, arr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                applied_ops.append({"op": "otsu_threshold"})

            else:
                raise ValueError(f"Unsupported preprocessing operation: {op}")

        out_h, out_w = arr.shape[:2]
        m_inv = np.linalg.inv(m_total)
        # Effective x/y scale magnitude from linear 2x2 submatrix
        sx_eff = math.hypot(m_total[0, 0], m_total[1, 0])
        sy_eff = math.hypot(m_total[0, 1], m_total[1, 1])

        transform = CoordinateTransform(
            source_width=int(src_w),
            source_height=int(src_h),
            source_render_dpi=float(source_render_dpi),
            target_width=int(out_w),
            target_height=int(out_h),
            scale_x=round(float(sx_eff), 6),
            scale_y=round(float(sy_eff), 6),
            rotation_deg=rot_applied,
            skew_angle_deg=round(float(skew_applied), 3),
            forward_matrix=[[round(float(v), 8) for v in row] for row in m_total[:2]],
            inverse_matrix=[[round(float(v), 8) for v in row] for row in m_inv[:2]],
        )

        out_img = Image.fromarray(arr)
        saved_path = ""
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(str(output_path), format="PNG")
            saved_path = str(output_path)

        post_skew = self.estimate_skew_angle(arr)
        metrics = self.compute_quality_metrics(arr, estimated_skew=post_skew)

        result = PreprocessedVariantResult(
            document_id=document_id,
            page_number=page_number,
            profile_name=profile.name,
            source_image_path=source_image_path,
            output_image_path=saved_path,
            applied_operations=applied_ops,
            coordinate_transform=transform,
            quality_metrics=metrics,
            notes=notes,
        )
        return out_img, result
