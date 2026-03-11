"""
Visualisation helpers — draw bounding boxes + labels on a frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from .model_loader import Detection


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    labels: list[str],
    box_color: tuple[int, int, int] = (0, 255, 0),
    box_thickness: int = 2,
    font_scale: float = 0.6,
    font_color: tuple[int, int, int] = (0, 255, 0),
    font_thickness: int = 2,
) -> np.ndarray:
    """Draw all detections onto *frame* (mutates in-place and returns it)."""
    for det in detections:
        # -- bounding box --
        cv2.rectangle(
            frame, (det.x1, det.y1), (det.x2, det.y2),
            box_color, box_thickness,
        )

        # -- label text --
        class_name = (
            labels[det.class_id]
            if det.class_id < len(labels)
            else f"id:{det.class_id}"
        )
        text = f"{class_name} {det.confidence:.2f}"

        # Background rectangle behind the text for readability
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness,
        )
        cv2.rectangle(
            frame,
            (det.x1, det.y1 - th - baseline - 4),
            (det.x1 + tw, det.y1),
            box_color,
            cv2.FILLED,
        )
        cv2.putText(
            frame, text,
            (det.x1, det.y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (0, 0, 0),  # black text on coloured background
            font_thickness,
            cv2.LINE_AA,
        )

    return frame


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """Overlay FPS counter at the top-left corner."""
    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 255, 255), 2, cv2.LINE_AA,
    )
    return frame
