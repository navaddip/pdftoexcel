"""Milestone 3 preparation interfaces: Voter card segmentation contracts (NO implementation yet)."""

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Tuple
from pydantic import BaseModel, Field


class BoundaryQuality(str, Enum):
    COMPLETE_BORDER = "COMPLETE_BORDER"
    INFERRED_MISSING_BORDER = "INFERRED_MISSING_BORDER"
    PARTIAL_EDGE_CARD = "PARTIAL_EDGE_CARD"
    OVERLAPPING_SUSPECT = "OVERLAPPING_SUSPECT"


class VoterCardCandidate(BaseModel):
    """Detected card candidate before Milestone 4 OCR."""

    document_id: str
    page_number: int
    card_index: int = Field(ge=1)
    bbox_preprocessed: Tuple[int, int, int, int]
    bbox_original_page: Tuple[float, float, float, float]
    reading_order_row: int = Field(ge=0)
    reading_order_col: int = Field(ge=0)
    layout_profile_name: str
    detection_confidence: float = Field(ge=0.0, le=1.0)
    boundary_quality: BoundaryQuality
    is_partial: bool = False
    crop_path: str = ""


class CardSegmenterInterface(ABC):
    """Abstract contract to be implemented in Milestone 3."""

    @abstractmethod
    def detect_cards(self, preprocessed_image_path: str, coordinate_transform_json: str) -> List[VoterCardCandidate]:
        raise NotImplementedError("Voter card segmentation belongs to Milestone 3.")
