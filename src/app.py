from __future__ import annotations

from dash import Dash

from src.callbacks.core import register_callbacks
from src.datasets.registry import DATASETS
from src.layout.main import build_layout
from src.models.registry import models_for_dataset


def create_app():
    default_dataset = next(iter(DATASETS.keys()))
    initial_models = models_for_dataset(default_dataset).values()

    app = Dash(__name__, title="Image Recognition Co-Learning")
    app.layout = build_layout(initial_models=initial_models, datasets=DATASETS)
    register_callbacks(app)
    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
