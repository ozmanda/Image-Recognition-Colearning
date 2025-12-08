"""Helpers for integrating the Hugging Face CarDD damage dataset."""
from __future__ import annotations

from typing import List


def load_labels() -> List[str]:
    """Return label names for CarDD from the datasets hub."""
    try:
        from datasets import get_dataset_config_names, load_dataset
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("datasets library is required to load CarDD labels.") from exc

    # CarDD has a single config; load split metadata only.
    configs = get_dataset_config_names("harpreetsahota/CarDD")
    config_name = configs[0] if configs else None
    ds = load_dataset("harpreetsahota/CarDD", name=config_name, split="train", streaming=True)
    features = ds.features if hasattr(ds, "features") else None
    label_feature = features.get("label") if features else None
    names = label_feature.names if label_feature and hasattr(label_feature, "names") else None
    return list(names) if names else []
