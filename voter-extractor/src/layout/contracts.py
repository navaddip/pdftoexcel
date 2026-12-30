"""Milestone 3 preparation interfaces: Layout detection contracts (NO implementation yet)."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
from pydantic import BaseModel, Field


class LayoutProfile(BaseModel):
    """Inferred page layout profile learned per page (not hardcoded 3 columns)."""

    page_number: int
    estimated_columns: int = Field(ge=0)
    estimated_rows: int = Field(ge=0)
    column_x_bounds: List[Tuple[int, int]] = Field(default_factory=list)
    row_y_bounds: List[Tuple[int, int]] = Field(default_factory=list)
    reading_order: str = "LTR_TTB"
    has_borders: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LayoutDetectorInterface(ABC):
    """Abstract contract to be implemented in Milestone 3."""

    @abstractmethod
    def analyze_page_layout(self, preprocessed_image_path: str, page_number: int) -> LayoutProfile:
        raise NotImplementedError("Layout detection belongs to Milestone 3.")
