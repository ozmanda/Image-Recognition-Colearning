"""Model base interfaces for the Image Recognition Co-Learning app."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Prediction:
    label: str
    confidence: float


@dataclass
class BaseModel:
    id: str
    name: str
    description: str
    supported_datasets: List[str] = field(default_factory=list)

    def predict(self, image_bytes: bytes, dataset_id: str) -> List[Prediction]:
        """Run inference. Implementations should return a ranked list of predictions."""
        raise NotImplementedError("predict must be implemented by subclasses.")
