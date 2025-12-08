# Image-Recognition-Colearning

Image recognition experiment for human-AI co-learning.

## Getting started
This repo was developed with python 3.10.11. To use TFDS an older TF verison (``2.12``) is needed due to ``tensorflow-metadata`` compatibility issues, see ``requirements.txt`` for other specific package verisons. 

To run the webserver:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the Dash app: `python -m src.app`
3. Open the local URL printed in the console.

## Structure
- `src/app.py` — Dash entry point.
- `src/layout/` — Layout composition for the UI.
- `src/callbacks/` — Callback wiring for uploads, samples, and inference.
- `src/models/` — Model interfaces and registry (stub implementations ready to swap).
- `src/datasets/` — Dataset registry with sample metadata for dog breeds and automobile damage.
- `src/assets/` — Static assets (CSS) automatically served by Dash.

## Datasets and models
- Datasets live as metadata in `src/datasets/registry.py`. Each entry defines `id`, `name`, `description`, class `labels`, and optional `sample_images` (data URIs or URLs). Replace the placeholders with your real label set and sample references. If you need filesystem-backed samples, add file paths/URLs here and adjust the loader to read them.
- Models are defined in `src/models/registry.py` and implement `BaseModel.predict(image_bytes, dataset_id)`. Swap the stub classes with your actual loaders (e.g., PyTorch/TF checkpoints) and update `supported_datasets` to control where each model appears. Keep prediction outputs as a ranked list of `Prediction(label, confidence)` to feed the UI. If models need to read files, add paths/config there or via environment variables.
- Run settings presets for `n_samples` and `time_limit` are defined in `src/callbacks/core.py` (`RUN_PRESETS`). Adjust those defaults or extend the callback if you need more knobs.

### Stanford Dogs (TFDS)
- The Stanford Dogs dataset is registered as `stanford-dogs` in `src/datasets/registry.py`.
- Labels are loaded via TensorFlow Datasets; install with `pip install tensorflow-datasets` (already listed in `requirements.txt`). If `tensorflow-datasets` is missing, labels will be empty and predictions will be blocked for this dataset.
- The loader lives in `src/datasets/stanford_dogs.py` and pulls the class names from TFDS metadata without downloading images. Swap the placeholder sample image entries with real examples or URLs if desired.

### CarDD (Hugging Face)
- The CarDD car-damage dataset is registered as `car-damage-cardd` in `src/datasets/registry.py`.
- Labels are loaded via the Hugging Face `datasets` package; install with `pip install datasets` (already in `requirements.txt`). If unavailable, labels will be empty and this dataset will be unusable until the dependency is installed.
- The loader lives in `src/datasets/cardd.py` and extracts label names from the dataset metadata. Adjust sample placeholders to real image URLs or paths if you want quick previews.
