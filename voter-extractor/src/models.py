"""Pydantic data models for Milestone 1 (Inspection & Classification) and Milestone 2 (Preprocessing)."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class PageOriginType(str, Enum):
    DIGITAL_NATIVE = "DIGITAL_NATIVE"
    SCANNED_IMAGE_ONLY = "SCANNED_IMAGE_ONLY"
    SCANNED_WITH_OCR_LAYER = "SCANNED_WITH_OCR_LAYER"
    MIXED_DIGITAL_RASTER = "MIXED_DIGITAL_RASTER"
    BLANK_OR_EMPTY = "BLANK_OR_EMPTY"


class PageCategory(str, Enum):
    COVER_METADATA = "COVER_METADATA"
    MAIN_ROLL = "MAIN_ROLL"
    ADDITIONS = "ADDITIONS"
    DELETIONS = "DELETIONS"
    MODIFICATIONS = "MODIFICATIONS"
    SUMMARY = "SUMMARY"
    MAP_POLLING_STATION = "MAP_POLLING_STATION"
    UNKNOWN = "UNKNOWN"


class TextExtractionStatus(str, Enum):
    NATIVE_VECTOR = "NATIVE_VECTOR"
    OCR_OVERLAY_UNRELIABLE = "OCR_OVERLAY_UNRELIABLE"
    NONE_IMAGE_ONLY = "NONE_IMAGE_ONLY"
    EMPTY = "EMPTY"


class ProcessingMethod(str, Enum):
    NATIVE_PLUS_VISUAL_VERIFY = "NATIVE_PLUS_VISUAL_VERIFY"
    RENDER_FOR_OCR = "RENDER_FOR_OCR"
    NON_VOTER_METADATA = "NON_VOTER_METADATA"
    NON_VOTER_MAP = "NON_VOTER_MAP"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class PageInspectionMetadata(BaseModel):
    """Low-level structural & visual inspection metrics for one PDF page."""

    document_id: str
    page_number: int = Field(ge=1)
    width_pt: float = Field(gt=0)
    height_pt: float = Field(gt=0)
    rotation: int = 0
    native_text_char_count: int = Field(ge=0)
    native_text_word_count: int = Field(ge=0)
    text_density_per_1k_pt2: float = Field(ge=0.0)
    has_native_text: bool
    fonts_detected: List[str] = Field(default_factory=list)
    is_ocr_overlay_text: bool = False
    image_count: int = Field(ge=0)
    image_coverage: float = Field(ge=0.0)
    source_image_max_dpi: Optional[float] = None
    has_color_images: bool = False
    page_origin_type: PageOriginType
    text_extraction_status: TextExtractionStatus
    mean_color_saturation: float = Field(default=0.0, ge=0.0)
    grid_card_candidates_estimate: int = Field(default=0, ge=0)
    table_line_count_estimate: int = Field(default=0, ge=0)
    native_text_preview: str = ""
    error_info: str = ""


class PageInventoryEntry(BaseModel):
    """Complete Phase 1 inventory record (saved to CSV and JSON)."""

    document_id: str
    page_number: int = Field(ge=1)
    page_category: PageCategory
    text_extraction_status: TextExtractionStatus
    image_coverage: float = Field(ge=0.0)
    processing_method: ProcessingMethod
    classification_confidence: float = Field(ge=0.0, le=1.0)
    error_info: str = ""

    # Rich audit fields for Milestone 2/3 readiness
    page_origin_type: PageOriginType
    width_pt: float
    height_pt: float
    rotation: int = 0
    native_text_char_count: int = 0
    text_density_per_1k_pt2: float = 0.0
    image_count: int = 0
    source_image_max_dpi: Optional[float] = None
    fonts_detected: List[str] = Field(default_factory=list)
    is_ocr_overlay_text: bool = False
    grid_card_candidates_estimate: int = 0
    classification_signals: List[str] = Field(default_factory=list)
    recommended_preprocessing_profile: str = "clean_digital"
    preview_image_path: str = ""
    reviewer_override_category: Optional[PageCategory] = None


class DocumentInventory(BaseModel):
    """Document-level inventory combining SHA256, structural checks, and all pages."""

    document_id: str
    sha256: str
    filename: str
    source_path: str
    file_size_bytes: int
    page_count: int
    pdf_format: str = ""
    producer: str = ""
    creator: str = ""
    is_encrypted: bool = False
    pikepdf_status: str = "not_checked"
    inspected_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    origin_counts: Dict[str, int] = Field(default_factory=dict)
    category_counts: Dict[str, int] = Field(default_factory=dict)
    unknown_pages: List[int] = Field(default_factory=list)
    pages: List[PageInventoryEntry] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class CoordinateTransform(BaseModel):
    """
    Invertible geometric mapping between original rendered page space and
    preprocessed variant image space. Supports mapping cropped card bboxes back
    to original coordinates (Milestone 2 requirement).
    """

    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    source_render_dpi: float = Field(gt=0)
    target_width: int = Field(gt=0)
    target_height: int = Field(gt=0)
    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation_deg: int = 0
    skew_angle_deg: float = 0.0
    # Combined 2x3 homogeneous affine matrix mapping (x_src, y_src) -> (x_dst, y_dst)
    forward_matrix: List[List[float]] = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    # Combined 2x3 inverse affine matrix mapping (x_dst, y_dst) -> (x_src, y_src)
    inverse_matrix: List[List[float]] = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )

    def map_point_to_target(self, x: float, y: float) -> Tuple[float, float]:
        m = self.forward_matrix
        return (m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2])

    def map_point_to_source(self, x: float, y: float) -> Tuple[float, float]:
        m = self.inverse_matrix
        return (m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2])

    def map_bbox_to_source(self, x: float, y: float, w: float, h: float) -> Tuple[float, float, float, float]:
        corners = [
            self.map_point_to_source(x, y),
            self.map_point_to_source(x + w, y),
            self.map_point_to_source(x, y + h),
            self.map_point_to_source(x + w, y + h),
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        min_x = max(0.0, min(xs))
        min_y = max(0.0, min(ys))
        max_x = min(float(self.source_width), max(xs))
        max_y = min(float(self.source_height), max(ys))
        return (round(min_x, 2), round(min_y, 2), round(max(0.0, max_x - min_x), 2), round(max(0.0, max_y - min_y), 2))


class PreprocessingStepConfig(BaseModel):
    op: str
    params: Dict[str, Any] = Field(default_factory=dict)


class PreprocessingProfileConfig(BaseModel):
    name: str
    description: str = ""
    steps: List[PreprocessingStepConfig] = Field(default_factory=list)


class ImageQualityMetrics(BaseModel):
    width: int
    height: int
    channels: int
    sharpness_laplacian_var: float
    rms_contrast: float
    mean_brightness: float
    foreground_ink_ratio: float
    estimated_skew_deg: float = 0.0


class PreprocessedVariantResult(BaseModel):
    document_id: str
    page_number: int
    profile_name: str
    source_image_path: str
    output_image_path: str
    applied_operations: List[Dict[str, Any]] = Field(default_factory=list)
    coordinate_transform: CoordinateTransform
    quality_metrics: ImageQualityMetrics
    notes: List[str] = Field(default_factory=list)


class VisualComparisonPageSummary(BaseModel):
    page_number: int
    page_category: PageCategory
    page_origin_type: PageOriginType
    source_image_dpi: Optional[float] = None
    recommended_profile: str
    comparison_strip_path: str
    zoom_crop_strip_path: str
    variants: List[PreprocessedVariantResult] = Field(default_factory=list)


class Milestone2Report(BaseModel):
    document_id: str
    filename: str
    render_dpi_used: float
    profiles_compared: List[str]
    html_report_path: str
    metadata_json_path: str
    pages_evaluated: List[VisualComparisonPageSummary] = Field(default_factory=list)
