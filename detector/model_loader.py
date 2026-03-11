"""
Model loader — returns a unified detector object based on config.yaml.

Supported families
------------------
* YOLOv5  (via ultralytics/yolov5 torch hub)
* YOLOv8  (via the `ultralytics` package)
* Faster R-CNN / SSD  (via torchvision)

Every loader returns an object that exposes:
    model.predict(frame) -> list[Detection]
where Detection = (x1, y1, x2, y2, confidence, class_id)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ── Unified detection result ─────────────────────────────────────────
@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int


# ── Base wrapper ─────────────────────────────────────────────────────
class BaseDetector:
    def predict(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError


# ── YOLOv5 (torch-hub) ──────────────────────────────────────────────
class YOLOv5Detector(BaseDetector):
    def __init__(self, variant: str, device: str, conf: float):
        self.model = torch.hub.load(
            "ultralytics/yolov5", variant, pretrained=True, trust_repo=True
        )
        self.model.to(device)
        self.model.conf = conf

    def predict(self, frame: np.ndarray) -> list[Detection]:
        results = self.model(frame)
        detections: list[Detection] = []
        for *box, conf, cls in results.xyxy[0].cpu().numpy():
            detections.append(
                Detection(
                    int(box[0]), int(box[1]), int(box[2]), int(box[3]),
                    float(conf), int(cls),
                )
            )
        return detections


# ── YOLOv8 (ultralytics) ────────────────────────────────────────────
class YOLOv8Detector(BaseDetector):
    def __init__(self, variant: str, device: str, conf: float):
        from ultralytics import YOLO

        self.model = YOLO(f"{variant}.pt")
        self.device = device
        self.conf = conf

    def predict(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame, device=self.device, conf=self.conf, verbose=False
        )
        detections: list[Detection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append(
                    Detection(
                        int(x1), int(y1), int(x2), int(y2),
                        float(box.conf[0]), int(box.cls[0]),
                    )
                )
        return detections


# ── Torchvision (Faster R-CNN / SSD) ────────────────────────────────
class TorchvisionDetector(BaseDetector):
    _MODEL_MAP = {
        "fasterrcnn_resnet50": "fasterrcnn_resnet50_fpn",
        "fasterrcnn_mobilenet": "fasterrcnn_mobilenet_v3_large_fpn",
        "ssd300_vgg16": "ssd300_vgg16",
        "ssdlite_mobilenet": "ssdlite320_mobilenet_v3_large",
    }

    def __init__(self, variant: str, device: str, conf: float):
        import torchvision.models.detection as det

        factory = getattr(det, self._MODEL_MAP[variant])
        self.model = factory(weights="DEFAULT").to(device).eval()
        self.device = device
        self.conf = conf

    @torch.no_grad()
    def predict(self, frame: np.ndarray) -> list[Detection]:
        import torchvision.transforms.functional as F

        img_tensor = F.to_tensor(frame).unsqueeze(0).to(self.device)
        outputs = self.model(img_tensor)[0]
        detections: list[Detection] = []
        for box, score, label in zip(
            outputs["boxes"], outputs["scores"], outputs["labels"]
        ):
            if float(score) < self.conf:
                continue
            x1, y1, x2, y2 = box.cpu().numpy()
            detections.append(
                Detection(
                    int(x1), int(y1), int(x2), int(y2),
                    float(score), int(label),
                )
            )
        return detections


# ── Factory ──────────────────────────────────────────────────────────
def load_model(cfg: dict) -> BaseDetector:
    """Build the right detector from the `model` section of config.yaml."""
    name: str = cfg["name"]
    conf: float = cfg.get("confidence_threshold", 0.5)

    device_setting = cfg.get("device", "auto")
    if device_setting == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_setting

    logger.info("Loading model '%s' on %s (conf=%.2f)", name, device, conf)

    if name.startswith("yolov5"):
        return YOLOv5Detector(name, device, conf)
    if name.startswith("yolov8"):
        return YOLOv8Detector(name, device, conf)
    if name in TorchvisionDetector._MODEL_MAP:
        return TorchvisionDetector(name, device, conf)

    raise ValueError(
        f"Unknown model '{name}'. Supported: "
        "yolov5s/m/l/x, yolov8n/s/m/l/x, "
        "fasterrcnn_resnet50, fasterrcnn_mobilenet, "
        "ssd300_vgg16, ssdlite_mobilenet"
    )
