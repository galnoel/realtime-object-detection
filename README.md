# Real-time Object Detection

Configurable real-time object detection using your webcam or a video file. Switch models and datasets by editing a single YAML config — no code changes required.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py                   # uses config.yaml
python main.py --config my.yaml  # use a different config
```

Press **q** in the display window to quit.

## Configuration (config.yaml)

### Switch the model

Edit the `model.name` field. Supported values:

| Model | Key |
|---|---|
| YOLOv5 small / medium / large / xlarge | `yolov5s`, `yolov5m`, `yolov5l`, `yolov5x` |
| YOLOv8 nano / small / medium / large / xlarge | `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x` |
| Faster R-CNN (ResNet-50) | `fasterrcnn_resnet50` |
| Faster R-CNN (MobileNet) | `fasterrcnn_mobilenet` |
| SSD 300 (VGG-16) | `ssd300_vgg16` |
| SSDLite (MobileNet) | `ssdlite_mobilenet` |

### Switch the dataset / labels

- **COCO (default):** `dataset.name: coco` — built-in 80-class COCO labels.
- **Custom classes:** Set `dataset.name: custom` and point `dataset.labels_file` to a text file with one class name per line.

### Change the video source

Set `source.input` to:
- `0` — default webcam
- `1`, `2`, … — other cameras
- A file path like `video.mp4`
- An RTSP URL like `rtsp://...`

### Display settings

Customise box colour, thickness, font size, and FPS overlay in the `display` section.

## Project Structure

```
object-detection2/
├── config.yaml              # All settings live here
├── requirements.txt
├── main.py                  # Entry point — capture + detect loop
├── detector/
│   ├── model_loader.py      # Loads any supported model
│   ├── dataset.py           # Resolves class labels
│   └── visualize.py         # Draws boxes + labels
└── README.md
```
