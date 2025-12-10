from __future__ import annotations

from dash import Input, Output, State, callback_context, html, no_update

from src.datasets.registry import DATASETS
from src.datasets.types import PLACEHOLDER_IMAGE
from src.models.registry import MODEL_REGISTRY, models_for_dataset
from src.processing.images import decode_data_uri
from src.datasets.cardd import load_data as load_cardd_data, tensor_to_data_uri


def _model_options_for_dataset(dataset_id):
    models = models_for_dataset(dataset_id) if dataset_id else MODEL_REGISTRY
    options = [
        {"label": model.name, "value": model.id, "title": model.description}
        for model in models.values()
    ]
    default_value = options[0]["value"] if options else None
    return options, default_value


RUN_PRESETS = {
    "quick": {"n_samples": 3, "time_limit": 10},
    "thorough": {"n_samples": 10, "time_limit": 60},
}


def register_callbacks(app):
    @app.callback(
        Output("model-dropdown", "options"),
        Output("model-dropdown", "value"),
        Output("dataset-description", "children"),
        Input("dataset-dropdown", "value"),
    )
    def sync_dataset_dependents(dataset_id):
        dataset = DATASETS.get(dataset_id)
        model_options, model_value = _model_options_for_dataset(dataset_id)
        dataset_description = dataset.description if dataset else "Pick a dataset."
        return model_options, model_value, dataset_description

    @app.callback(
        Output("cardd-viewer", "style"),
        Input("dataset-dropdown", "value"),
    )
    def toggle_cardd_controls(dataset_id):
        if dataset_id == "car-damage-cardd":
            return {}
        return {"display": "none"}

    @app.callback(
        Output("model-description", "children"),
        Input("model-dropdown", "value"),
    )
    def show_model_description(model_id):
        model = MODEL_REGISTRY.get(model_id)
        return model.description if model else "Select a model to view details."

    @app.callback(
        Output("image-store", "data"),
        Output("preview-status", "children"),
        Output("cardd-status", "children"),
        Input("dataset-dropdown", "value"),
        Input("next-sample", "n_clicks"),
        Input("cardd-load", "n_clicks"),
        State("cardd-style", "value"),
        State("cardd-split", "value"),
        State("image-store", "data"),
    )
    def set_default_image(dataset_id, n_clicks, cardd_clicks, cardd_style, cardd_split, image_store):
        dataset = DATASETS.get(dataset_id)
        samples = dataset.sample_images if dataset else []
        loader = dataset.sample_loader if dataset else None
        count = dataset.sample_count if dataset else None

        trigger = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
        idx = n_clicks or 0
        if trigger != "next-sample":
            idx = 0

        if trigger == "cardd-load" and dataset_id == "car-damage-cardd":
            style = (cardd_style or "coco").lower()
            split = cardd_split or "train"
            try:
                imgs, annotations = load_cardd_data(split=split, style=style)
            except Exception as exc:
                msg = f"CarDD load failed ({type(exc).__name__}): {exc}"
                return (
                    image_store or {"content": PLACEHOLDER_IMAGE, "label": "none", "id": "none"},
                    msg,
                    msg,
                )

            if not imgs:
                msg = "CarDD load returned no images."
                return (
                    image_store or {"content": PLACEHOLDER_IMAGE, "label": "none", "id": "none"},
                    msg,
                    msg,
                )

            image_ids = sorted(imgs.keys())
            offset = (cardd_clicks or 1) - 1
            image_id = image_ids[offset % len(image_ids)]
            data_uri = tensor_to_data_uri(imgs[image_id])

            if style == "coco":
                categories = {c["id"]: c["name"] for c in annotations.get("categories", [])}
                anns = annotations.get("annotations", {}).get(image_id, [])
                labels = [categories.get(a.get("category_id"), str(a.get("category_id"))) for a in anns]
                label_counts = ", ".join(labels) if labels else "no labels"
                detail = f"Detections: {label_counts}"
            else:
                mask = annotations.get(image_id, {}).get("mask")
                edge = annotations.get(image_id, {}).get("edge")
                mask_shape = tuple(mask.shape) if hasattr(mask, "shape") else ()
                edge_shape = tuple(edge.shape) if hasattr(edge, "shape") else ()
                detail = f"Masks: mask{mask_shape}, edge{edge_shape}"

            status = f"[CarDD] {style.upper()} {split} image id {image_id} ({offset % len(image_ids) + 1}/{len(image_ids)})"
            return (
                {"content": data_uri, "label": f"CarDD-{style}-{image_id}", "id": f"carDD-{image_id}"},
                status,
                detail,
            )

        if loader:
            use_idx = idx if count is None else (idx % count)
            try:
                sample = loader(use_idx)
            except Exception as exc:
                sample = None
                loader_error = f"TFDS load failed ({type(exc).__name__}): {exc}"
            else:
                loader_error = None

            if sample:
                return (
                    {"content": sample.content or PLACEHOLDER_IMAGE, "label": sample.label, "id": sample.id},
                    f"[{dataset_id}] TFDS sample #{use_idx + 1}" if count else f"[{dataset_id}] TFDS sample index {use_idx}",
                    "",
                )

            # Fall back to static samples if loader yielded nothing
            if samples:
                sample = samples[idx % len(samples)]
                content = sample.content or PLACEHOLDER_IMAGE
                status = loader_error or "TFDS sample unavailable; using fallback sample."
                return (
                    {"content": content, "label": sample.label, "id": sample.id},
                    status,
                    "",
                )

            return (
                {"content": PLACEHOLDER_IMAGE, "label": "none", "id": "none"},
                loader_error or "TFDS sample unavailable (dependency or download missing).",
                "",
            )

        if samples:
            sample = samples[idx % len(samples)]
            content = sample.content or PLACEHOLDER_IMAGE
            return {"content": content, "label": sample.label, "id": sample.id}, f"[{dataset_id}] static sample", ""

        return {"content": PLACEHOLDER_IMAGE, "label": "none", "id": "none"}, "No samples configured for this dataset.", ""

    @app.callback(
        Output("image-preview", "children"),
        Input("image-store", "data"),
        Input("heatmap-button", "n_clicks"),
        State("prediction-store", "data"),
    )
    def render_preview(image_data, heatmap_clicks, prediction_data):
        if not image_data or not image_data.get("content"):
            return html.Div("No image loaded yet.", className="muted")

        base_img = html.Div(
            [
                html.Img(src=image_data["content"], className="preview-img"),
                html.Div(f"Source: {image_data.get('label', '')}", className="muted"),
            ]
        )
        show_heatmap = bool(heatmap_clicks and heatmap_clicks % 2 == 1 and prediction_data)
        if not show_heatmap:
            return base_img

        return html.Div(
            className="preview-stack",
            children=[
                base_img,
                html.Div(className="heatmap-overlay"),
                html.Div("Heatmap overlay (placeholder)", className="heatmap-label"),
            ],
        )

    @app.callback(
        Output("prediction-store", "data"),
        Output("primary-prediction", "children"),
        Output("confidence-display", "children"),
        Output("status-message", "children"),
        Input("run-inference", "n_clicks"),
        State("dataset-dropdown", "value"),
        State("model-dropdown", "value"),
        State("image-store", "data"),
        State("n-samples-input", "value"),
        State("time-limit-input", "value"),
        prevent_initial_call=True,
    )
    def run_inference(n_clicks, dataset_id, model_id, image_data, n_samples, time_limit):
        if not image_data or not image_data.get("content"):
            return no_update, "", "", "No image to process."

        model = MODEL_REGISTRY.get(model_id)
        if not model:
            return no_update, "", "", "Model not found."

        image_bytes = decode_data_uri(image_data["content"])
        if not image_bytes:
            return no_update, "", "", "Image decoding failed."

        predictions = model.predict(image_bytes=image_bytes, dataset_id=dataset_id)
        if not predictions:
            return {}, "No prediction", "", "Inference returned nothing."

        top = predictions[0]
        info = {
            "primary": {"label": top.label, "confidence": top.confidence},
            "secondary": [
                {"label": pred.label, "confidence": pred.confidence} for pred in predictions[1:]
            ],
        }
        status_bits = [f"Predicted with {model.name}"]
        if n_samples:
            status_bits.append(f"n={n_samples}")
        if time_limit:
            status_bits.append(f"t={time_limit}s")
        status = " | ".join(status_bits)
        return info, top.label, f"{top.confidence:.2f}", status

    @app.callback(
        Output("secondary-predictions", "children"),
        Output("secondary-predictions", "style"),
        Input("toggle-secondary", "n_clicks"),
        State("prediction-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_secondary(n_clicks, prediction_data):
        if not prediction_data:
            return html.Div("No secondary predictions yet.", className="muted"), {"display": "none"}
        is_open = n_clicks % 2 == 1
        style = {"display": "block"} if is_open else {"display": "none"}
        rows = [
            html.Div(
                className="prediction-row",
                children=[
                    html.Span(item["label"], className="label"),
                    html.Span(f"{item['confidence']:.2f}", className="score"),
                ],
            )
            for item in prediction_data.get("secondary", [])
        ]
        if not rows:
            rows = [html.Div("No secondary classes returned.", className="muted")]
        return html.Div(rows, className="prediction-table"), style

    @app.callback(
        Output("n-samples-input", "value"),
        Output("time-limit-input", "value"),
        Input("load-settings", "n_clicks"),
        State("preset-dropdown", "value"),
        prevent_initial_call=True,
    )
    def load_run_settings(n_clicks, preset_value):
        preset = RUN_PRESETS.get(preset_value or "")
        if not preset:
            return no_update, no_update
        return preset["n_samples"], preset["time_limit"]
