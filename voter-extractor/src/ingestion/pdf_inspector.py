"""Milestone 1: Robust PDF structural inspection and page preview rendering (no OCR)."""

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pymupdf
from PIL import Image

from app.config import (
    CLASSIFICATION_RULES_PATH,
    PREPROCESSING_CONFIG_PATH,
    load_json_config,
)
from src.models import (
    PageInspectionMetadata,
    PageOriginType,
    TextExtractionStatus,
)

logger = logging.getLogger(__name__)


class PDFInspectionError(RuntimeError):
    """Raised when a PDF cannot be opened or fails structural validation."""


class PDFInspector:
    """
    Inspects PDF files at document and page levels using PyMuPDF (and optional pikepdf):
    - SHA256 digest & file metadata
    - Dimensions, rotation, embedded fonts, GlyphLessFont OCR-overlay detection
    - Text count, text density, embedded image coverage, and source raster DPI
    - Lightweight visual layout cues (color saturation, card-grid & table line estimates)
    - Preview rendering into PNG without OCR
    """

    def __init__(
        self,
        rules_path: Path = CLASSIFICATION_RULES_PATH,
        prep_config_path: Path = PREPROCESSING_CONFIG_PATH,
    ):
        self.rules = load_json_config(rules_path)
        self.prep_cfg = load_json_config(prep_config_path)
        self.ocr_overlay_fonts = [f.lower() for f in self.rules.get("ocr_overlay_fonts", ["glyphlessfont"])]
        self.thresholds = self.rules.get("thresholds", {})
        self.card_geom = self.rules.get("visual_card_geometry", {})

    @staticmethod
    def compute_sha256(pdf_path: Path) -> str:
        h = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def inspect_with_pikepdf(pdf_path: Path) -> Tuple[str, List[str]]:
        """Run optional pikepdf structural check without failing if pikepdf is absent."""
        warnings: List[str] = []
        try:
            import pikepdf  # type: ignore

            with pikepdf.open(str(pdf_path)) as pdf:
                ver = getattr(pdf, "pdf_version", "unknown")
                return f"ok (pdf_version={ver}, pages={len(pdf.pages)})", warnings
        except ImportError:
            warnings.append("pikepdf not installed; structural inspection performed via PyMuPDF only.")
            return "not_installed (pymupdf_fallback)", warnings
        except Exception as exc:
            warnings.append(f"pikepdf structural warning: {exc}")
            return f"warning: {exc}", warnings

    def render_page(self, page: pymupdf.Page, target_dpi: int = 150) -> Tuple[Image.Image, float]:
        """
        Render a PyMuPDF page cleanly, normalizing oversized page canvases (>1200 pt)
        to A4 physical proportions if encountered. Returns (RGB PIL Image, effective_dpi).
        """
        rect = page.rect
        r_cfg = self.prep_cfg.get("rendering", {})
        oversize_thresh = float(r_cfg.get("oversize_pt_threshold", 1200.0))
        a4_w_in = float(r_cfg.get("a4_width_inches", 8.2677))

        if rect.width > oversize_thresh:
            target_px_w = target_dpi * a4_w_in
            scale = target_px_w / rect.width
            mat = pymupdf.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            eff_dpi = float(target_dpi)
        else:
            pix = page.get_pixmap(dpi=target_dpi, alpha=False)
            eff_dpi = float(target_dpi)

        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img, eff_dpi

    def _compute_visual_layout_cues(self, preview_img: Image.Image) -> Tuple[float, int, int]:
        """
        Extract visual-only structural cues from a preview render (no OCR):
        1. Mean HSV color saturation (distinguishes color maps/photos from B/W rolls)
        2. Bordered card-like contour count (supports visual card-grid detection)
        3. Long horizontal/vertical rule count (distinguishes tabular cover/summary pages)
        """
        rgb = np.array(preview_img.convert("RGB"))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mean_sat = float(hsv[:, :, 1].mean()) / 255.0

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        min_w = int(w * float(self.card_geom.get("min_width_ratio", 0.22)))
        max_w = int(w * float(self.card_geom.get("max_width_ratio", 0.42)))
        min_h = int(h * float(self.card_geom.get("min_height_ratio", 0.055)))
        max_h = int(h * float(self.card_geom.get("max_height_ratio", 0.145)))
        min_ar = float(self.card_geom.get("min_aspect_ratio", 1.6))
        max_ar = float(self.card_geom.get("max_aspect_ratio", 3.5))
        min_bsup = float(self.card_geom.get("min_border_support", 0.65))

        raw_boxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            ar = bw / float(bh)
            if not (min_ar <= ar <= max_ar):
                continue
            # Check border pixel support on top/bottom/left/right edges
            pad = 2
            top = (binary[max(0, by - pad):min(h, by + pad + 1), bx:bx + bw].max(axis=0) > 0).mean()
            bot = (binary[max(0, by + bh - 1 - pad):min(h, by + bh + pad), bx:bx + bw].max(axis=0) > 0).mean()
            lft = (binary[by:by + bh, max(0, bx - pad):min(w, bx + pad + 1)].max(axis=1) > 0).mean()
            rgt = (binary[by:by + bh, max(0, bx + bw - 1 - pad):min(w, bx + bw + pad)].max(axis=1) > 0).mean()
            if min(float(top), float(bot), float(lft), float(rgt)) < min_bsup:
                continue
            raw_boxes.append((bx, by, bw, bh))

        # Deduplicate overlapping contours
        raw_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        kept: List[Tuple[int, int, int, int]] = []
        for box in raw_boxes:
            x1, y1, bw, bh = box
            x2, y2 = x1 + bw, y1 + bh
            dup = False
            for kx, ky, kw, kh in kept:
                ix1, iy1 = max(x1, kx), max(y1, ky)
                ix2, iy2 = min(x2, kx + kw), min(y2, ky + kh)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter / float(min(bw * bh, kw * kh)) > 0.65:
                        dup = True
                        break
            if not dup:
                kept.append(box)

        # Estimate long table lines (>= 50% page width)
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, int(w * 0.45)), 1))
        long_h = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
        h_contours, _ = cv2.findContours(long_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        table_lines = len(h_contours)

        return round(mean_sat, 4), len(kept), table_lines

    def inspect_document(
        self,
        pdf_path: Path,
        preview_dir: Optional[Path] = None,
        preview_dpi: Optional[int] = None,
        render_previews: bool = True,
    ) -> Tuple[Dict[str, Any], List[PageInspectionMetadata], Dict[int, str], List[str]]:
        """
        Inspect every page of a PDF and optionally save preview PNGs.
        Returns (doc_meta, page_metadata_list, page_full_text_map, warnings).
        """
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            raise PDFInspectionError(f"PDF file not found: {pdf_file}")

        sha256 = self.compute_sha256(pdf_file)
        document_id = sha256[:16]
        pike_status, warnings = self.inspect_with_pikepdf(pdf_file)
        use_dpi = preview_dpi or int(self.prep_cfg.get("rendering", {}).get("preview_dpi", 150))

        if render_previews and preview_dir is not None:
            preview_dir.mkdir(parents=True, exist_ok=True)

        try:
            doc = pymupdf.open(str(pdf_file))
        except Exception as exc:
            raise PDFInspectionError(f"PyMuPDF failed to open PDF {pdf_file}: {exc}") from exc

        doc_meta = {
            "document_id": document_id,
            "sha256": sha256,
            "filename": pdf_file.name,
            "source_path": str(pdf_file.resolve()),
            "file_size_bytes": pdf_file.stat().st_size,
            "page_count": len(doc),
            "pdf_format": (doc.metadata or {}).get("format", "") if doc.metadata else "",
            "producer": (doc.metadata or {}).get("producer", "") if doc.metadata else "",
            "creator": (doc.metadata or {}).get("creator", "") if doc.metadata else "",
            "is_encrypted": bool(doc.is_encrypted),
            "pikepdf_status": pike_status,
        }

        if len(doc) == 0:
            doc.close()
            raise PDFInspectionError(f"PDF contains 0 pages: {pdf_file}")

        min_text_chars = int(self.thresholds.get("min_text_chars_for_digital", 60))
        full_img_cov = float(self.thresholds.get("full_image_coverage_ratio", 0.85))

        page_meta_list: List[PageInspectionMetadata] = []
        page_texts: Dict[int, str] = {}

        try:
            for idx in range(len(doc)):
                pno = idx + 1
                page = doc[idx]
                rect = page.rect
                page_area = max(1.0, float(rect.width * rect.height))

                raw_text = page.get_text("text") or ""
                stripped = raw_text.strip()
                char_count = len(stripped)
                word_count = len(stripped.split())
                text_density = round((char_count / page_area) * 1000.0, 3)
                has_native_text = char_count >= min_text_chars

                fonts_raw = page.get_fonts(full=True) or []
                font_names = sorted({str(f[3]) for f in fonts_raw if len(f) > 3 and f[3]})
                is_ocr_overlay = any(
                    any(ov in fn.lower() for ov in self.ocr_overlay_fonts) for fn in font_names
                )

                imgs_info = page.get_image_info(xrefs=True) or []
                raw_imgs = page.get_images(full=True) or []
                image_count = max(len(imgs_info), len(raw_imgs))
                covered_area = 0.0
                max_source_dpi: Optional[float] = None
                has_color = False

                for ii in imgs_info:
                    bbox = ii.get("bbox", (0, 0, 0, 0))
                    bw_pt = max(0.0, float(bbox[2]) - float(bbox[0]))
                    bh_pt = max(0.0, float(bbox[3]) - float(bbox[1]))
                    covered_area += bw_pt * bh_pt
                    if int(ii.get("colorspace", 1) or 1) >= 3:
                        has_color = True
                    px_w = float(ii.get("width", 0) or 0)
                    px_h = float(ii.get("height", 0) or 0)
                    if bw_pt > 10.0 and px_w > 0:
                        est_xdpi = px_w / (bw_pt / 72.0)
                        est_ydpi = px_h / max(1.0, bh_pt / 72.0)
                        dpi_val = round(min(est_xdpi, est_ydpi), 1)
                        max_source_dpi = dpi_val if max_source_dpi is None else max(max_source_dpi, dpi_val)

                image_coverage = round(min(1.0, covered_area / page_area), 4)

                # Always inspect preview image for visual structure cues (and save if requested)
                preview_img, _ = self.render_page(page, target_dpi=use_dpi)
                if render_previews and preview_dir is not None:
                    preview_img.save(str(preview_dir / f"page_{pno:03d}.png"), format="PNG")

                mean_sat, grid_cands, table_lines = self._compute_visual_layout_cues(preview_img)

                # Classify page origin (digital vs scanned vs searchable OCR overlay vs mixed vs blank)
                if char_count == 0 and image_count == 0:
                    origin = PageOriginType.BLANK_OR_EMPTY
                    text_status = TextExtractionStatus.EMPTY
                elif image_coverage >= full_img_cov:
                    if not has_native_text:
                        origin = PageOriginType.SCANNED_IMAGE_ONLY
                        text_status = TextExtractionStatus.NONE_IMAGE_ONLY
                    elif is_ocr_overlay:
                        origin = PageOriginType.SCANNED_WITH_OCR_LAYER
                        text_status = TextExtractionStatus.OCR_OVERLAY_UNRELIABLE
                    else:
                        origin = PageOriginType.MIXED_DIGITAL_RASTER
                        text_status = TextExtractionStatus.NATIVE_VECTOR
                elif has_native_text and not is_ocr_overlay:
                    if image_count == 0 or image_coverage < 0.15:
                        origin = PageOriginType.DIGITAL_NATIVE
                    else:
                        origin = PageOriginType.MIXED_DIGITAL_RASTER
                    text_status = TextExtractionStatus.NATIVE_VECTOR
                else:
                    origin = PageOriginType.MIXED_DIGITAL_RASTER if has_native_text else PageOriginType.SCANNED_IMAGE_ONLY
                    text_status = (
                        TextExtractionStatus.OCR_OVERLAY_UNRELIABLE
                        if is_ocr_overlay
                        else (TextExtractionStatus.NATIVE_VECTOR if has_native_text else TextExtractionStatus.NONE_IMAGE_ONLY)
                    )

                page_texts[pno] = raw_text
                page_meta_list.append(
                    PageInspectionMetadata(
                        document_id=document_id,
                        page_number=pno,
                        width_pt=round(float(rect.width), 2),
                        height_pt=round(float(rect.height), 2),
                        rotation=int(page.rotation or 0),
                        native_text_char_count=char_count,
                        native_text_word_count=word_count,
                        text_density_per_1k_pt2=text_density,
                        has_native_text=has_native_text,
                        fonts_detected=font_names,
                        is_ocr_overlay_text=is_ocr_overlay,
                        image_count=image_count,
                        image_coverage=image_coverage,
                        source_image_max_dpi=max_source_dpi,
                        has_color_images=has_color,
                        page_origin_type=origin,
                        text_extraction_status=text_status,
                        mean_color_saturation=mean_sat,
                        grid_card_candidates_estimate=grid_cands,
                        table_line_count_estimate=table_lines,
                        native_text_preview=" ".join(stripped.split())[:220],
                        error_info="",
                    )
                )
        finally:
            doc.close()

        return doc_meta, page_meta_list, page_texts, warnings
