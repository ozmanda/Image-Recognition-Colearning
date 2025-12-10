from __future__ import annotations

from dash import dcc, html


def build_layout(initial_models, datasets):
    dataset_options = [
        {"label": dataset.name, "value": dataset.id, "title": dataset.description}
        for dataset in datasets.values()
    ]

    initial_dataset = dataset_options[0]["value"] if dataset_options else None
    initial_model_options = [
        {"label": model.name, "value": model.id, "title": model.description}
        for model in initial_models
    ]

    return html.Div(
        className="page",
        children=[
            dcc.Store(id="image-store"),
            dcc.Store(id="status-store"),
            dcc.Store(id="prediction-store"),
            html.Header(
                className="header",
                children=[
                    html.Div(
                        [
                            html.H1("Image Recognition Co-Learning"),
                            html.P(
                                "Upload images, pick a model, and co-learn with predictions "
                                "for dog breeds or automobile damage."
                            ),
                        ]
                    )
                ],
            ),
            html.Section(
                className="controls",
                children=[
                    html.Div(
                        className="control-card",
                        children=[
                            html.Label("Dataset"),
                            dcc.Dropdown(
                                id="dataset-dropdown",
                                options=dataset_options,
                                value=initial_dataset,
                                clearable=False,
                            ),
                            html.P(id="dataset-description", className="muted"),
                        ],
                    ),
                    html.Div(
                        className="control-card",
                        children=[
                            html.Label("Model"),
                            dcc.Dropdown(
                                id="model-dropdown",
                                options=initial_model_options,
                                value=initial_model_options[0]["value"] if initial_model_options else None,
                                clearable=False,
                            ),
                            html.Div(id="model-description", className="muted"),
                        ],
                    ),
                    html.Div(
                        className="control-card run-settings",
                        children=[
                            html.Label("Run settings"),
                            dcc.Dropdown(
                                id="preset-dropdown",
                                placeholder="Pick a preset",
                                options=[
                                    {"label": "Quick sanity", "value": "quick"},
                                    {"label": "Thorough", "value": "thorough"},
                                ],
                                clearable=True,
                            ),
                            html.Div(
                                className="run-fields",
                                children=[
                                    html.Div(
                                        [
                                            html.Label("n. samples"),
                                            dcc.Input(
                                                id="n-samples-input",
                                                type="number",
                                                placeholder="e.g. 5",
                                                min=1,
                                            ),
                                        ]
                                    ),
                                    html.Div(
                                        [
                                            html.Label("time limit (s)"),
                                            dcc.Input(
                                                id="time-limit-input",
                                                type="number",
                                                placeholder="e.g. 30",
                                                min=1,
                                            ),
                                        ]
                                    ),
                                ],
                            ),
                            html.Div(
                                className="run-actions",
                                children=[
                                    html.Button(
                                        "Load settings",
                                        id="load-settings",
                                        n_clicks=0,
                                        className="ghost",
                                    ),
                                    html.Button(
                                        "Start",
                                        id="run-inference",
                                        n_clicks=0,
                                        className="primary",
                                    ),
                                    html.Span(id="status-message", className="muted"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            html.Section(
                className="results",
                children=[
                    html.Div(
                        className="card",
                        children=[
                            html.Div(
                                className="card-header",
                                children=[
                                    html.H3("Preview"),
                                    html.Button(
                                        "Next sample",
                                        id="next-sample",
                                        n_clicks=0,
                                        className="ghost",
                                    ),
                                ],
                            ),
                            html.Div(
                                id="cardd-viewer",
                                className="cardd-viewer",
                                children=[
                                    html.Div(
                                        className="cardd-grid",
                                        children=[
                                            html.Div(
                                                children=[
                                                    html.Label("CarDD style"),
                                                    dcc.Dropdown(
                                                        id="cardd-style",
                                                        options=[
                                                            {"label": "COCO (detection)", "value": "coco"},
                                                            {"label": "SOD (salient mask)", "value": "sod"},
                                                        ],
                                                        value="coco",
                                                        clearable=False,
                                                    ),
                                                ]
                                            ),
                                            html.Div(
                                                children=[
                                                    html.Label("Split"),
                                                    dcc.Dropdown(
                                                        id="cardd-split",
                                                        options=[
                                                            {"label": "Train", "value": "train"},
                                                            {"label": "Validation", "value": "val"},
                                                            {"label": "Test", "value": "test"},
                                                        ],
                                                        value="train",
                                                        clearable=False,
                                                    ),
                                                ]
                                            ),
                                            html.Button(
                                                "Load dataset image",
                                                id="cardd-load",
                                                n_clicks=0,
                                                className="ghost",
                                            ),
                                        ],
                                    ),
                                    html.Div(id="cardd-status", className="muted"),
                                ],
                                style={"display": "none"},
                            ),
                            html.Div(id="image-preview", className="image-preview"),
                            html.Div(id="preview-status", className="muted"),
                        ],
                    ),
                    html.Div(
                        className="card",
                        children=[
                            html.H3("Predictions"),
                            html.Div(
                                className="prediction-summary",
                                children=[
                                    html.Div(
                                        [
                                            html.Span("AI Prediction", className="label"),
                                            html.Strong(id="primary-prediction"),
                                        ]
                                    ),
                                    html.Div(
                                        [
                                            html.Span("Confidence", className="label"),
                                            html.Span(id="confidence-display"),
                                        ]
                                    ),
                                ],
                            ),
                            html.Div(
                                className="prediction-actions",
                                children=[
                                    html.Button(
                                        "Show secondary classifications",
                                        id="toggle-secondary",
                                        n_clicks=0,
                                        className="ghost",
                                    ),
                                    html.Button(
                                        "Heatmap overlay",
                                        id="heatmap-button",
                                        n_clicks=0,
                                        className="ghost",
                                    ),
                                ],
                            ),
                            html.Div(id="secondary-predictions", style={"display": "none"}),
                        ],
                    ),
                ],
            ),
        ],
    )
