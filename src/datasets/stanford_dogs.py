"""Helpers for integrating the TFDS Stanford Dogs dataset."""
from __future__ import annotations

import base64
import io
from typing import List, Optional

from src.datasets.types import SampleImage


def load_labels() -> List[str]:
    """Return the Stanford Dogs label list using tensorflow-datasets."""
    try:
        import tensorflow_datasets as tfds
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("tensorflow-datasets is required to load Stanford Dogs labels.") from exc

    builder = tfds.builder("stanford_dogs")
    return list(builder.info.features["label"].names)


def load_count() -> Optional[int]:
    """Return number of samples in the train split."""
    try:
        import tensorflow_datasets as tfds
    except Exception:
        return None
    try:
        builder = tfds.builder("stanford_dogs")
        return int(builder.info.splits["train"].num_examples)
    except Exception:
        return None


def _encode_image_to_data_uri(image_array) -> Optional[str]:
    try:
        from PIL import Image
    except Exception:
        return None

    try:
        img = Image.fromarray(image_array)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None


def load_sample_image(index: int = 0) -> Optional[SampleImage]:
    """Load a single sample image and label from TFDS."""
    try:
        import tensorflow_datasets as tfds
        import tensorflow as tf  # noqa: F401 - required for tfds decoding
    except Exception:
        return None

    try:
        ds = tfds.load("stanford_dogs", split="train", shuffle_files=False, with_info=False)
    except Exception:
        return None

    try:
        iterator = iter(ds)
        for _ in range(index):
            next(iterator)
        sample = next(iterator)
    except Exception:
        return None

    image = sample.get("image")
    label_idx = sample.get("label")
    if image is None or label_idx is None:
        return None

    data_uri = _encode_image_to_data_uri(image)
    if not data_uri:
        return None

    try:
        builder = tfds.builder("stanford_dogs")
        label_name = builder.info.features["label"].int2str(int(label_idx))
    except Exception:
        label_name = f"label_{label_idx}"

    return SampleImage(id=f"stanford-sample-{index}", label=label_name, content=data_uri)
