"""
Dataset / label manager — resolves class IDs to human-readable names.

Built-in datasets
-----------------
* **coco** — 80 COCO classes (person, car, dog, …)

Custom labels
-------------
Set ``dataset.name: custom`` and ``dataset.labels_file: path/to/labels.txt``
in config.yaml.  The file should contain one class name per line.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# fmt: off
COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]
# fmt: on


def load_labels(cfg: dict) -> list[str]:
    """Return an ordered list of class names from the dataset config section."""
    name = cfg.get("name", "coco")

    if name == "coco":
        logger.info("Using built-in COCO labels (%d classes)", len(COCO_LABELS))
        return COCO_LABELS

    if name == "custom":
        labels_path = Path(cfg.get("labels_file", "labels.txt"))
        if not labels_path.exists():
            raise FileNotFoundError(
                f"Custom labels file not found: {labels_path.resolve()}"
            )
        labels = [
            line.strip()
            for line in labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        logger.info(
            "Loaded %d custom labels from %s", len(labels), labels_path
        )
        return labels

    raise ValueError(
        f"Unknown dataset '{name}'. Use 'coco' or 'custom' "
        "(with a labels_file path)."
    )
