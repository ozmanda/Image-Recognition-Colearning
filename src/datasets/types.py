from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional


PLACEHOLDER_IMAGE = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='240' height='160'>"
    "<rect width='240' height='160' fill='%23f2f4f7'/>"
    "<text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' "
    "fill='%238a94ab' font-size='14' font-family='Arial, sans-serif'>"
    "Sample%20unavailable"
    "</text>"
    "</svg>"
)


@dataclass
class SampleImage:
    id: str
    label: str
    content: str = PLACEHOLDER_IMAGE
    description: Optional[str] = None


@dataclass
class Dataset:
    id: str
    name: str
    description: str
    labels: List[str] = field(default_factory=list)
    sample_images: List[SampleImage] = field(default_factory=list)
    sample_loader: Optional[Callable[[int], Optional[SampleImage]]] = None
    sample_count: Optional[int] = None

    def sample_by_id(self, sample_id: str) -> Optional[SampleImage]:
        return next((item for item in self.sample_images if item.id == sample_id), None)
