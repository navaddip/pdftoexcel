"""Milestone 2: Visual side-by-side comparison report generator for representative pages."""

import html
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.ingestion.pdf_inspector import PDFInspector
from src.models import (
    DocumentInventory,
    Milestone2Report,
    PageCategory,
    PageInventoryEntry,
    PreprocessedVariantResult,
    VisualComparisonPageSummary,
)
from src.preprocessing.pipeline import ImagePreprocessor


class VisualComparisonReporter:
    """
    Renders representative PDF pages cleanly without mutating originals, runs configured
    preprocessing profiles, saves full + zoomed diagnostic strips, and builds a self-contained
    HTML + JSON visual comparison report for human inspection before Milestone 3 segmentation.
    """

    def __init__(
        self,
        inspector: PDFInspector,
        preprocessor: ImagePreprocessor,
    ):
        self.inspector = inspector
        self.preprocessor = preprocessor

    @staticmethod
    def select_representative_pages(
        inventory: DocumentInventory,
        max_main_roll_samples: int = 3,
    ) -> List[PageInventoryEntry]:
        """Select diverse pages across every discovered category without hardcoding page numbers."""
        by_cat: Dict[PageCategory, List[PageInventoryEntry]] = {}
        for p in inventory.pages:
            by_cat.setdefault(p.page_category, []).append(p)

        chosen: List[PageInventoryEntry] = []
        seen_pnos = set()

        def _pick(entry: PageInventoryEntry):
            if entry.page_number not in seen_pnos:
                seen_pnos.add(entry.page_number)
                chosen.append(entry)

        for cat in (
            PageCategory.COVER_METADATA,
            PageCategory.MAP_POLLING_STATION,
            PageCategory.ADDITIONS,
            PageCategory.DELETIONS,
            PageCategory.MODIFICATIONS,
            PageCategory.SUMMARY,
            PageCategory.UNKNOWN,
        ):
            if cat in by_cat and by_cat[cat]:
                _pick(by_cat[cat][0])

        main_pages = by_cat.get(PageCategory.MAIN_ROLL, [])
        if main_pages:
            # First page, middle page (often contains modifications/deletions), last page (partial grid)
            indices = [0]
            if len(main_pages) >= 3:
                indices.append(len(main_pages) // 2)
            if len(main_pages) >= 2:
                indices.append(len(main_pages) - 1)
            for idx in indices[:max_main_roll_samples]:
                _pick(main_pages[idx])

        chosen.sort(key=lambda e: e.page_number)
        return chosen

    @staticmethod
    def _build_side_by_side_grid(
        labeled_images: List[tuple],
        output_path: Path,
        thumb_width: int = 440,
    ) -> Path:
        """Compose a horizontal comparison sheet with header labels."""
        pad = 16
        banner_h = 34
        resized: List[tuple] = []
        max_h = 100
        for label, pil_im in labeled_images:
            rgb = pil_im.convert("RGB")
            scale = thumb_width / float(max(1, rgb.width))
            th = max(60, int(round(rgb.height * scale)))
            tile = rgb.resize((thumb_width, th), Image.Resampling.LANCZOS)
            max_h = max(max_h, th)
            resized.append((label, tile))

        total_w = pad + len(resized) * (thumb_width + pad)
        total_h = pad + banner_h + max_h + pad
        canvas = Image.new("RGB", (total_w, total_h), (245, 247, 250))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        x = pad
        for label, tile in resized:
            draw.rectangle([x, pad, x + thumb_width, pad + banner_h], fill=(30, 58, 138))
            draw.text((x + 8, pad + 10), label[:56], fill=(255, 255, 255), font=font)
            canvas.paste(tile, (x, pad + banner_h))
            draw.rectangle([x, pad, x + thumb_width, pad + banner_h + tile.height], outline=(180, 190, 205), width=1)
            x += thumb_width + pad

        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(output_path), format="PNG")
        return output_path

    @staticmethod
    def _extract_zoom_viewport(pil_im: Image.Image, y_ratio_start: float, y_ratio_end: float) -> Image.Image:
        """Fixed proportional inspection viewport crop (NOT card segmentation) to inspect text crispness."""
        w, h = pil_im.size
        x0 = int(w * 0.03)
        x1 = int(w * 0.68)
        y0 = max(0, int(h * y_ratio_start))
        y1 = min(h, int(h * y_ratio_end))
        if y1 <= y0 + 10:
            y0, y1 = 0, min(h, 300)
        return pil_im.crop((x0, y0, x1, y1))

    def generate_report(
        self,
        pdf_path: Path,
        inventory: DocumentInventory,
        output_dir: Path,
        profiles: Optional[Sequence[str]] = None,
        standard_dpi: int = 300,
        representative_pages: Optional[List[int]] = None,
    ) -> Milestone2Report:
        """
        Run preprocessing variants across representative pages, save originals & variants,
        build comparison PNG strips, and write visual_comparison_report.html + JSON.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        originals_dir = output_dir / "originals"
        variants_dir = output_dir / "variants"
        strips_dir = output_dir / "comparison_strips"
        for d in (originals_dir, variants_dir, strips_dir):
            d.mkdir(parents=True, exist_ok=True)

        use_profiles = list(profiles) if profiles else [
            "clean_digital",
            "low_res_scan",
            "faint_text",
            "noisy_background",
            "low_contrast_text",
        ]

        if representative_pages:
            rep_set = set(representative_pages)
            selected = [p for p in inventory.pages if p.page_number in rep_set]
        else:
            selected = self.select_representative_pages(inventory)

        pages_eval: List[VisualComparisonPageSummary] = []

        doc = pymupdf.open(str(pdf_path))
        try:
            for entry in selected:
                pno = entry.page_number
                page = doc[pno - 1]
                orig_img, eff_dpi = self.inspector.render_page(page, target_dpi=standard_dpi)
                orig_path = originals_dir / f"page_{pno:03d}_orig_{standard_dpi}dpi.png"
                orig_img.save(str(orig_path), format="PNG")

                orig_im, orig_res = self.preprocessor.apply_profile(
                    source_image=orig_img,
                    profile_name="original",
                    document_id=inventory.document_id,
                    page_number=pno,
                    source_image_path=str(orig_path),
                    output_path=None,
                    source_render_dpi=eff_dpi,
                    source_embedded_dpi=entry.source_image_max_dpi,
                )

                variant_results: List[PreprocessedVariantResult] = [orig_res]
                full_tiles = [(f"Original ({eff_dpi:.0f} DPI) sharp={orig_res.quality_metrics.sharpness_laplacian_var}", orig_im)]
                zoom_tiles = [("Original (Diagnostic Band)", self._extract_zoom_viewport(orig_im, 0.14, 0.30))]

                for prof in use_profiles:
                    out_png = variants_dir / f"page_{pno:03d}_{prof}.png"
                    v_img, v_res = self.preprocessor.apply_profile(
                        source_image=orig_img,
                        profile_name=prof,
                        document_id=inventory.document_id,
                        page_number=pno,
                        source_image_path=str(orig_path),
                        output_path=out_png,
                        source_render_dpi=eff_dpi,
                        source_embedded_dpi=entry.source_image_max_dpi,
                    )
                    variant_results.append(v_res)
                    qm = v_res.quality_metrics
                    full_tiles.append((f"{prof} | sharp={qm.sharpness_laplacian_var} ink={qm.foreground_ink_ratio}", v_img))
                    zoom_tiles.append((f"{prof} (zoom)", self._extract_zoom_viewport(v_img, 0.14, 0.30)))

                full_strip = self._build_side_by_side_grid(
                    full_tiles, strips_dir / f"page_{pno:03d}_full_comparison.png", thumb_width=360
                )
                zoom_strip = self._build_side_by_side_grid(
                    zoom_tiles, strips_dir / f"page_{pno:03d}_zoom_comparison.png", thumb_width=420
                )

                pages_eval.append(
                    VisualComparisonPageSummary(
                        page_number=pno,
                        page_category=entry.page_category,
                        page_origin_type=entry.page_origin_type,
                        source_image_dpi=entry.source_image_max_dpi,
                        recommended_profile=entry.recommended_preprocessing_profile,
                        comparison_strip_path=str(full_strip),
                        zoom_crop_strip_path=str(zoom_strip),
                        variants=variant_results,
                    )
                )
        finally:
            doc.close()

        html_path = output_dir / "visual_comparison_report.html"
        json_path = output_dir / "preprocessing_report.json"

        report = Milestone2Report(
            document_id=inventory.document_id,
            filename=inventory.filename,
            render_dpi_used=float(standard_dpi),
            profiles_compared=["original"] + use_profiles,
            html_report_path=str(html_path),
            metadata_json_path=str(json_path),
            pages_evaluated=pages_eval,
        )

        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        self._write_html_report(report, inventory, html_path, output_dir)
        return report

    @staticmethod
    def _write_html_report(
        report: Milestone2Report,
        inventory: DocumentInventory,
        html_path: Path,
        base_dir: Path,
    ) -> None:
        sections: List[str] = []
        for pg in report.pages_evaluated:
            rel_full = Path(pg.comparison_strip_path).relative_to(base_dir).as_posix()
            rel_zoom = Path(pg.zoom_crop_strip_path).relative_to(base_dir).as_posix()

            rows_html = []
            for vr in pg.variants:
                qm = vr.quality_metrics
                ct = vr.coordinate_transform
                ops = ", ".join(o["op"] for o in vr.applied_operations) or "none (original preserved)"
                rows_html.append(
                    f"<tr>"
                    f"<td><code>{html.escape(vr.profile_name)}</code></td>"
                    f"<td>{qm.width}x{qm.height}</td>"
                    f"<td>{qm.sharpness_laplacian_var:.1f}</td>"
                    f"<td>{qm.rms_contrast:.1f}</td>"
                    f"<td>{qm.foreground_ink_ratio:.4f}</td>"
                    f"<td>{ct.skew_angle_deg:.3f}&deg;</td>"
                    f"<td>({ct.scale_x:.3f}, {ct.scale_y:.3f})</td>"
                    f"<td>{html.escape(ops)}</td>"
                    f"</tr>"
                )

            sections.append(
                f"""
                <section class="card">
                  <h2>Page {pg.page_number} &mdash; {html.escape(pg.page_category.value)}</h2>
                  <p class="meta">Origin: <b>{html.escape(pg.page_origin_type.value)}</b> | Source Embedded DPI: <b>{pg.source_image_dpi or 'Vector/N/A'}</b> | Recommended Profile: <code>{html.escape(pg.recommended_profile)}</code></p>
                  <table>
                    <thead><tr><th>Profile</th><th>Size</th><th>Sharpness (Laplacian)</th><th>Contrast</th><th>Ink Ratio</th><th>Skew</th><th>Scale</th><th>Applied Steps</th></tr></thead>
                    <tbody>{''.join(rows_html)}</tbody>
                  </table>
                  <h3>Full-Page Visual Comparison</h3>
                  <img src="{html.escape(rel_full)}" alt="Full comparison page {pg.page_number}">
                  <h3>Zoomed Diagnostic Strip</h3>
                  <img src="{html.escape(rel_zoom)}" alt="Zoom comparison page {pg.page_number}">
                </section>
                """
            )

        doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Milestone 1 &amp; 2 Visual Inspection &amp; Preprocessing Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    h1, h2, h3 {{ color: #f8fafc; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 24px; }}
    .meta {{ color: #94a3b8; font-size: 14px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }}
    th, td {{ border: 1px solid #334155; padding: 6px 8px; text-align: left; }}
    th {{ background: #0f172a; color: #93c5fd; }}
    img {{ max-width: 100%; border: 1px solid #475569; border-radius: 6px; background: #fff; margin-top: 6px; }}
    code {{ background: #0f172a; padding: 2px 5px; border-radius: 4px; color: #fde68a; }}
  </style>
</head>
<body>
  <h1>Milestone 1 &amp; 2: PDF Inspection &amp; Image Preprocessing Comparison</h1>
  <div class="card">
    <p><b>File:</b> {html.escape(report.filename)} | <b>Document ID:</b> <code>{html.escape(report.document_id)}</code> | <b>Pages:</b> {inventory.page_count} | <b>Base Render DPI:</b> {report.render_dpi_used:.0f}</p>
    <p><b>Page Categories:</b> {html.escape(str(inventory.category_counts))}</p>
    <p><b>Origin Types:</b> {html.escape(str(inventory.origin_counts))}</p>
    <p><b>Note:</b> OCR and field extraction are intentionally excluded in Milestones 1 &amp; 2.</p>
  </div>
  {''.join(sections)}
</body>
</html>"""
        html_path.write_text(doc_html, encoding="utf-8")
