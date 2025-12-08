"""Simple model registry with pluggable pre-trained models."""
from __future__ import annotations

import hashlib
from typing import Dict, List

from src.datasets.registry import DATASETS
from .base import BaseModel, Prediction


class StubClassifierModel(BaseModel):
    """Placeholder model that produces deterministic pseudo-scores."""

    def predict(self, image_bytes: bytes, dataset_id: str) -> List[Prediction]:
        dataset = DATASETS.get(dataset_id)
        if not dataset:
            return []

        labels = dataset.labels
        if not labels:
            return []

        digest = hashlib.sha256(image_bytes + dataset_id.encode("utf-8") + self.id.encode("utf-8")).digest()
        scored = []
        for idx, label in enumerate(labels):
            weight = digest[idx % len(digest)] / 255.0
            scored.append((label, weight))

        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[: min(5, len(scored))]
        return [Prediction(label=label, confidence=round(score, 3)) for label, score in top]


MODEL_REGISTRY: Dict[str, BaseModel] = {
    "dogbreed-mobilenet": StubClassifierModel(
        id="dogbreed-mobilenet",
        name="Dog Breed MobilenetV3",
        description="Pre-trained dog breed classifier (placeholder). Swap with your exported model.",
        supported_datasets=["dog-breed"],
    ),
    "autodamage-efficientnet": StubClassifierModel(
        id="autodamage-efficientnet",
        name="Automobile Damage EfficientNet",
        description="Automobile exterior damage detector (placeholder).",
        supported_datasets=["automobile-damage"],
    ),
    "cardd-efficientnet": StubClassifierModel(
        id="cardd-efficientnet",
        name="Car Damage (CarDD) EfficientNet",
        description="CarDD automobile damage detector (placeholder).",
        supported_datasets=["car-damage-cardd"],
    ),
    "shared-vit": StubClassifierModel(
        id="shared-vit",
        name="Vision Transformer (shared)",
        description="Generic ViT backbone finetuned per dataset (placeholder).",
        supported_datasets=["dog-breed", "automobile-damage", "car-damage-cardd"],
    ),
}


def models_for_dataset(dataset_id: str) -> Dict[str, BaseModel]:
    return {mid: model for mid, model in MODEL_REGISTRY.items() if dataset_id in model.supported_datasets}
