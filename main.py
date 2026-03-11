#!/usr/bin/env python3
"""
Real-time Object Detection
===========================
Reads config.yaml, loads the chosen model & labels, opens the camera / video
source, and runs detection in a loop — drawing labelled bounding boxes on
every frame.

Usage
-----
    python main.py                  # uses config.yaml in the same directory
    python main.py --config my.yaml # use a different config file

Press **q** in the display window to quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import yaml

from detector.model_loader import load_model
from detector.dataset import load_labels
from detector.visualize import draw_detections, draw_fps

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        logger.error("Config file not found: %s", config_path.resolve())
        sys.exit(1)
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Object Detection")
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to the YAML config file (default: config.yaml)",
    )
    args = parser.parse_args()

    # ── Load configuration ───────────────────────────────────────────
    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    dataset_cfg = cfg["dataset"]
    source_cfg = cfg["source"]
    display_cfg = cfg.get("display", {})

    # ── Initialise model & labels ────────────────────────────────────
    model = load_model(model_cfg)
    labels = load_labels(dataset_cfg)

    # ── Display settings ─────────────────────────────────────────────
    box_color = tuple(display_cfg.get("box_color", [0, 255, 0]))
    box_thickness = display_cfg.get("box_thickness", 2)
    font_scale = display_cfg.get("font_scale", 0.6)
    font_color = tuple(display_cfg.get("font_color", [0, 255, 0]))
    font_thickness = display_cfg.get("font_thickness", 2)
    show_fps = display_cfg.get("show_fps", True)
    show_window = display_cfg.get("show_window", True)

    # ── Open video source ────────────────────────────────────────────
    source_input = source_cfg.get("input", 0)
    # If input is an integer string like "0", convert to int for webcam
    if isinstance(source_input, str) and source_input.isdigit():
        source_input = int(source_input)

    cap = cv2.VideoCapture(source_input)
    if not cap.isOpened():
        logger.error("Cannot open video source: %s", source_input)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, source_cfg.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, source_cfg.get("height", 720))

    logger.info(
        "Source opened (%dx%d) — press 'q' to quit.",
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )

    # ── Main loop ────────────────────────────────────────────────────
    prev_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("End of stream or cannot read frame.")
                break

            # Detect objects
            detections = model.predict(frame)

            # Draw results
            draw_detections(
                frame, detections, labels,
                box_color=box_color,
                box_thickness=box_thickness,
                font_scale=font_scale,
                font_color=font_color,
                font_thickness=font_thickness,
            )

            # FPS counter
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-9)
            prev_time = now
            if show_fps:
                draw_fps(frame, fps)

            # Display
            if show_window:
                cv2.imshow("Object Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit requested.")
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Cleaned up — goodbye.")


if __name__ == "__main__":
    main()
