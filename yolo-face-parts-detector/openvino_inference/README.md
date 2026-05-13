# OpenVINO Inference

Use this folder to run YOLOv8 inference on Intel GPUs (Arc iGPU, Lunar Lake, etc.) via OpenVINO.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Export the model

```bash
python export_model.py -m ../models/yolov8n.pt
```

For FP16 (recommended for iGPU — smaller & faster):
```bash
python export_model.py -m ../models/yolov8n.pt --half
```

This creates `yolov8n_pt_openvino_model/` with `.xml` + `.bin` files.

## 2. Run inference

```bash
python run_openvino.py \
    -m yolov8n_pt_openvino_model/ \
    -p ../../mouth_dataset/yawn/ \
    -o runs/reports_yawn
```

Force CPU if iGPU is not detected:
```bash
python run_openvino.py -m yolov8n_pt_openvino_model/ -p ../../mouth_dataset/yawn/ --device CPU
```

## Options

- `--conf` : confidence threshold (default: 0.25)
- `--iou`  : NMS IoU threshold (default: 0.45)
- `--device` : `GPU`, `CPU`, or `AUTO` (default: `GPU`)
