"""Milestone 1: Content & layout-driven page classifier (no hardcoded page numbers, no OCR)."""

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from app.config import CLASSIFICATION_RULES_PATH, load_json_config
from src.models import (
    DocumentInventory,
    PageCategory,
    PageInspectionMetadata,
    PageInventoryEntry,
    PageOriginType,
    ProcessingMethod,
)


class PageClassifier:
    """
    Classifies each inspected PDF page using a multi-signal combination:
    - Keywords in native text / header lines (when present)
    - Geometry & structural cues (card-grid contour counts, table lines)
    - Visual color metrics (HSV saturation distinguishing photo/map pages)

    Never relies on hardcoded page numbers. Supports manual reviewer overrides.
    """

    def __init__(self, rules_path: Path = CLASSIFICATION_RULES_PATH):
        self.rules = load_json_config(rules_path)
        self.keywords = self.rules.get("keywords", {})
        self.thresholds = self.rules.get("thresholds", {})

    @staticmethod
    def _match_keywords(text_lower: str, phrases: List[str]) -> List[str]:
        return [p for p in phrases if p.lower() in text_lower]

    def _recommend_preprocessing_profile(
        self,
        meta: PageInspectionMetadata,
        category: PageCategory,
    ) -> str:
        if meta.page_origin_type == PageOriginType.DIGITAL_NATIVE:
            return "clean_digital"
        if meta.source_image_max_dpi is not None and meta.source_image_max_dpi < 250.0:
            return "low_res_scan"
        if category in (PageCategory.MAP_POLLING_STATION,):
            return "clean_digital"
        return "clean_digital"

    def classify_page(
        self,
        meta: PageInspectionMetadata,
        full_text: str = "",
        preview_image_path: str = "",
        override_category: Optional[PageCategory] = None,
    ) -> PageInventoryEntry:
        text_lower = " ".join((full_text or "").lower().split())
        header_lower = " ".join((full_text or "").splitlines()[:8]).lower()
        min_cards = int(self.thresholds.get("min_grid_card_candidates", 4))
        sat_thresh = float(self.thresholds.get("map_color_saturation_min", 0.035))

        signals: List[str] = []

        if override_category is not None:
            category = override_category
            confidence = 1.0
            signals.append(f"Manual override applied: {override_category.value}")
        elif meta.page_origin_type == PageOriginType.BLANK_OR_EMPTY:
            category = PageCategory.UNKNOWN
            confidence = 0.95
            signals.append("Page is blank (zero native text and zero embedded images)")
        else:
            # Evaluate keyword hits across candidate categories
            summary_hits = self._match_keywords(text_lower, self.keywords.get("SUMMARY", []))
            add_header_hits = self._match_keywords(header_lower, self.keywords.get("ADDITIONS", []))
            del_header_hits = self._match_keywords(header_lower, self.keywords.get("DELETIONS", []))
            mod_header_hits = self._match_keywords(header_lower, self.keywords.get("MODIFICATIONS", []))
            add_any_hits = add_header_hits or self._match_keywords(text_lower, self.keywords.get("ADDITIONS", []))
            del_any_hits = del_header_hits or self._match_keywords(text_lower, self.keywords.get("DELETIONS", []))
            mod_any_hits = mod_header_hits or self._match_keywords(text_lower, self.keywords.get("MODIFICATIONS", []))
            map_hits = self._match_keywords(text_lower, self.keywords.get("MAP_POLLING_STATION", []))
            cover_hits = self._match_keywords(text_lower, self.keywords.get("COVER_METADATA", []))
            roll_hits = self._match_keywords(text_lower, self.keywords.get("MAIN_ROLL", []))

            # Priority resolution avoids summary tables that mention "List of Additions" / "List of Deletions"
            if len(summary_hits) >= 2 or (summary_hits and meta.grid_card_candidates_estimate < min_cards and "summary of electors" in text_lower):
                category = PageCategory.SUMMARY
                confidence = min(0.99, 0.72 + 0.08 * len(summary_hits))
                signals.append(f"Summary keywords matched ({summary_hits}); card_grid_est={meta.grid_card_candidates_estimate}")

            elif (add_header_hits or (add_any_hits and meta.grid_card_candidates_estimate >= 1)) and not summary_hits:
                category = PageCategory.ADDITIONS
                confidence = min(0.98, 0.75 + 0.05 * len(add_any_hits) + (0.10 if meta.grid_card_candidates_estimate >= min_cards else 0.0))
                signals.append(f"Additions header matched ({add_any_hits}); card_grid_est={meta.grid_card_candidates_estimate}")

            elif (del_header_hits or (del_any_hits and meta.grid_card_candidates_estimate >= 1)) and not summary_hits:
                category = PageCategory.DELETIONS
                confidence = min(0.98, 0.75 + 0.05 * len(del_any_hits))
                signals.append(f"Deletions header matched ({del_any_hits}); card_grid_est={meta.grid_card_candidates_estimate}")

            elif (mod_header_hits or (mod_any_hits and meta.grid_card_candidates_estimate >= 1)) and not summary_hits:
                category = PageCategory.MODIFICATIONS
                confidence = min(0.97, 0.75 + 0.05 * len(mod_any_hits))
                signals.append(f"Modifications header matched ({mod_any_hits}); card_grid_est={meta.grid_card_candidates_estimate}")

            elif map_hits or (
                (meta.has_color_images or meta.mean_color_saturation >= sat_thresh)
                and meta.grid_card_candidates_estimate < min_cards
                and len(roll_hits) == 0
                and len(cover_hits) == 0
            ):
                category = PageCategory.MAP_POLLING_STATION
                confidence = min(0.97, 0.65 + 0.08 * len(map_hits) + (0.15 if meta.mean_color_saturation >= sat_thresh else 0.0))
                signals.append(
                    f"Map/photo signals: keywords={map_hits}, color_sat={meta.mean_color_saturation:.4f}, has_color={meta.has_color_images}"
                )

            elif len(cover_hits) >= 2 and meta.grid_card_candidates_estimate < min_cards:
                category = PageCategory.COVER_METADATA
                confidence = min(0.98, 0.70 + 0.07 * len(cover_hits))
                signals.append(f"Cover/metadata keywords matched ({cover_hits}); card_grid_est={meta.grid_card_candidates_estimate}")

            elif meta.grid_card_candidates_estimate >= min_cards or len(roll_hits) >= 2:
                category = PageCategory.MAIN_ROLL
                conf_base = 0.70 if meta.has_native_text else 0.55
                if meta.grid_card_candidates_estimate >= min_cards:
                    conf_base += 0.15
                if roll_hits:
                    conf_base += min(0.12, 0.04 * len(roll_hits))
                confidence = round(min(0.98, conf_base), 3)
                signals.append(
                    f"Main roll evidence: card_grid_est={meta.grid_card_candidates_estimate}, keywords={roll_hits[:4]}"
                )
                if meta.text_extraction_status.value == "NONE_IMAGE_ONLY":
                    signals.append("Image-only scan without native text; confirm Main vs Supplement header in Milestone 4 OCR")

            else:
                category = PageCategory.UNKNOWN
                confidence = 0.25
                signals.append(
                    f"Insufficient signals: card_grid_est={meta.grid_card_candidates_estimate}, "
                    f"color_sat={meta.mean_color_saturation:.4f}, chars={meta.native_text_char_count}"
                )

        # Processing method derived cleanly from page category & origin
        if category == PageCategory.UNKNOWN:
            proc_method = ProcessingMethod.MANUAL_REVIEW
        elif category == PageCategory.COVER_METADATA:
            proc_method = ProcessingMethod.NON_VOTER_METADATA
        elif category == PageCategory.MAP_POLLING_STATION:
            proc_method = ProcessingMethod.NON_VOTER_MAP
        elif meta.page_origin_type == PageOriginType.DIGITAL_NATIVE:
            proc_method = ProcessingMethod.NATIVE_PLUS_VISUAL_VERIFY
        else:
            proc_method = ProcessingMethod.RENDER_FOR_OCR

        err_msg = meta.error_info
        if category == PageCategory.UNKNOWN and not err_msg:
            err_msg = f"Unclassified/unknown page requires inspection ({'; '.join(signals)})"

        return PageInventoryEntry(
            document_id=meta.document_id,
            page_number=meta.page_number,
            page_category=category,
            text_extraction_status=meta.text_extraction_status,
            image_coverage=meta.image_coverage,
            processing_method=proc_method,
            classification_confidence=round(confidence, 3),
            error_info=err_msg,
            page_origin_type=meta.page_origin_type,
            width_pt=meta.width_pt,
            height_pt=meta.height_pt,
            rotation=meta.rotation,
            native_text_char_count=meta.native_text_char_count,
            text_density_per_1k_pt2=meta.text_density_per_1k_pt2,
            image_count=meta.image_count,
            source_image_max_dpi=meta.source_image_max_dpi,
            fonts_detected=meta.fonts_detected,
            is_ocr_overlay_text=meta.is_ocr_overlay_text,
            grid_card_candidates_estimate=meta.grid_card_candidates_estimate,
            classification_signals=signals,
            recommended_preprocessing_profile=self._recommend_preprocessing_profile(meta, category),
            preview_image_path=preview_image_path,
            reviewer_override_category=override_category,
        )

    def classify_document(
        self,
        doc_meta: Dict[str, Any],
        page_metas: List[PageInspectionMetadata],
        page_texts: Dict[int, str],
        preview_dir: Optional[Path] = None,
        warnings: Optional[List[str]] = None,
        overrides: Optional[Dict[int, PageCategory]] = None,
    ) -> DocumentInventory:
        entries: List[PageInventoryEntry] = []
        overrides = overrides or {}
        for pm in page_metas:
            prev_path = str((preview_dir / f"page_{pm.page_number:03d}.png")) if preview_dir else ""
            entry = self.classify_page(
                meta=pm,
                full_text=page_texts.get(pm.page_number, ""),
                preview_image_path=prev_path,
                override_category=overrides.get(pm.page_number),
            )
            entries.append(entry)

        cat_counts = Counter(e.page_category.value for e in entries)
        origin_counts = Counter(e.page_origin_type.value for e in entries)
        unknown_pages = [e.page_number for e in entries if e.page_category == PageCategory.UNKNOWN]

        return DocumentInventory(
            document_id=doc_meta["document_id"],
            sha256=doc_meta["sha256"],
            filename=doc_meta["filename"],
            source_path=doc_meta["source_path"],
            file_size_bytes=doc_meta["file_size_bytes"],
            page_count=doc_meta["page_count"],
            pdf_format=doc_meta.get("pdf_format", ""),
            producer=doc_meta.get("producer", ""),
            creator=doc_meta.get("creator", ""),
            is_encrypted=doc_meta.get("is_encrypted", False),
            pikepdf_status=doc_meta.get("pikepdf_status", ""),
            origin_counts=dict(origin_counts),
            category_counts=dict(cat_counts),
            unknown_pages=unknown_pages,
            pages=entries,
            warnings=warnings or [],
        )

    @staticmethod
    def load_overrides_file(overrides_path: Optional[Path]) -> Dict[int, PageCategory]:
        """Load optional JSON map { 'page_number_str': 'CATEGORY_NAME' } for manual correction."""
        if overrides_path is None or not Path(overrides_path).exists():
            return {}
        raw = json.loads(Path(overrides_path).read_text(encoding="utf-8"))
        out: Dict[int, PageCategory] = {}
        for k, v in raw.items():
            out[int(k)] = PageCategory(str(v))
        return out

    @staticmethod
    def save_inventory(
        inventory: DocumentInventory,
        output_dir: Path,
        prefix: str = "page_inventory",
    ) -> Dict[str, Path]:
        """Write complete Milestone 1 inventory to both JSON and CSV."""
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{prefix}.json"
        csv_path = output_dir / f"{prefix}.csv"

        json_path.write_text(inventory.model_dump_json(indent=2), encoding="utf-8")

        rows = []
        for p in inventory.pages:
            d = p.model_dump()
            d["page_category"] = p.page_category.value
            d["text_extraction_status"] = p.text_extraction_status.value
            d["processing_method"] = p.processing_method.value
            d["page_origin_type"] = p.page_origin_type.value
            d["reviewer_override_category"] = p.reviewer_override_category.value if p.reviewer_override_category else ""
            d["fonts_detected"] = "; ".join(p.fonts_detected)
            d["classification_signals"] = " | ".join(p.classification_signals)
            rows.append(d)

        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        return {"json": json_path, "csv": csv_path}
