"""Dataset registry for co-learning app."""
from __future__ import annotations

from typing import Dict

from src.datasets.cardd import load_labels as load_cardd_labels
from src.datasets.stanford_dogs import load_labels as load_stanford_labels
from src.datasets.stanford_dogs import load_sample_image as load_stanford_sample
from src.datasets.stanford_dogs import load_count as load_stanford_count
from src.datasets.types import Dataset, SampleImage, PLACEHOLDER_IMAGE

try:
    STANFORD_DOG_LABELS = load_stanford_labels()
except Exception:
    STANFORD_DOG_LABELS = []

try:
    STANFORD_DOG_COUNT = load_stanford_count()
except Exception:
    STANFORD_DOG_COUNT = None

try:
    CARDD_LABELS = load_cardd_labels()
except Exception:
    CARDD_LABELS = []


DATASETS: Dict[str, Dataset] = {
    "dog-breed": Dataset(
        id="dog-breed",
        name="Dog Breed Classification",
        description="Upload a dog photo and predict breed.",
        labels=[
            "golden_retriever",
            "german_shepherd",
            "beagle",
            "bulldog",
            "poodle",
            "labrador_retriever",
        ],
        sample_images=[
            SampleImage(
                id="dog-sample-1",
                label="golden_retriever",
                content="https://upload.wikimedia.org/wikipedia/commons/7/71/Golden_Retriever_medium-to-light_coat.jpg",
            ),
            SampleImage(
                id="dog-sample-2",
                label="german_shepherd",
                content="https://upload.wikimedia.org/wikipedia/commons/2/26/German_Shepherd_Dog.jpg",
            ),
        ],
    ),
    "automobile-damage": Dataset(
        id="automobile-damage",
        name="Automobile Damage Assessment",
        description="Upload a vehicle exterior photo to identify visible damage.",
        labels=[
            "no_damage",
            "scratched_paint",
            "dented_panel",
            "broken_light",
            "shattered_glass",
        ],
        sample_images=[
            SampleImage(
                id="auto-sample-1",
                label="scratched_paint",
                content="https://upload.wikimedia.org/wikipedia/commons/6/6d/Car_scratches_and_dent.jpg",
            ),
            SampleImage(
                id="auto-sample-2",
                label="dented_panel",
                content="https://upload.wikimedia.org/wikipedia/commons/f/f6/Rear-end_collision.jpg",
            ),
        ],
    ),
    "stanford-dogs": Dataset(
        id="stanford-dogs",
        name="Stanford Dogs (TFDS)",
        description="120 fine-grained dog breeds from the Stanford Dogs dataset.",
        labels=STANFORD_DOG_LABELS,
        sample_loader=load_stanford_sample,
        sample_count=STANFORD_DOG_COUNT,
        sample_images=[
            SampleImage(
                id="stanford-placeholder-1",
                label="n02085620-Chihuahua",
                content=(
                    "data:image/svg+xml;utf8,"
                    "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='220'>"
                    "<rect width='320' height='220' fill='%23fff4f0'/>"
                    "<text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' "
                    "fill='%23944' font-size='15' font-family='Arial'>Chihuahua sample</text>"
                    "</svg>"
                ),
            ),
            SampleImage(
                id="stanford-placeholder-2",
                label="n02085782-Japanese_spaniel",
                content=(
                    "data:image/svg+xml;utf8,"
                    "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='220'>"
                    "<rect width='320' height='220' fill='%23eefbf3'/>"
                    "<text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' "
                    "fill='%233f7a4a' font-size='15' font-family='Arial'>Japanese spaniel sample</text>"
                    "</svg>"
                ),
            ),
        ],
    ),
    "car-damage-cardd": Dataset(
        id="car-damage-cardd",
        name="Car Damage (CarDD)",
        description="Automobile exterior damage dataset from the CarDD (Hugging Face) collection.",
        labels=CARDD_LABELS,
        sample_images=[
            SampleImage(
                id="cardd-placeholder-1",
                label="damage",
                content=(
                    "data:image/svg+xml;utf8,"
                    "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='220'>"
                    "<rect width='320' height='220' fill='%23fff0f3'/>"
                    "<path d='M40 150 Q100 80 180 120 T280 150' stroke='%23c1121f' stroke-width='4' fill='none'/>"
                    "<text x='50%' y='55%' dominant-baseline='middle' text-anchor='middle' "
                    "fill='%23c1121f' font-size='15' font-family='Arial'>Damage sample</text>"
                    "</svg>"
                ),
            ),
            SampleImage(
                id="cardd-placeholder-2",
                label="no_damage",
                content=(
                    "data:image/svg+xml;utf8,"
                    "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='220'>"
                    "<rect width='320' height='220' fill='%23f4fff6'/>"
                    "<rect x='60' y='110' width='200' height='40' rx='10' fill='%2359a14f'/>"
                    "<text x='50%' y='52%' dominant-baseline='middle' text-anchor='middle' "
                    "fill='%234c6a3c' font-size='15' font-family='Arial'>No damage sample</text>"
                    "</svg>"
                ),
            ),
        ],
    ),
}
