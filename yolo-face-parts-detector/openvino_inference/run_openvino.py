"""
Run YOLOv8 OpenVINO inference on a folder of images.
Outputs a CSV report with detections.

Usage:
    python run_openvino.py \\
        -m yolo-face-parts-detector/models/yolov8n_openvino_model/ \\
        -p mouth_dataset/yawn/ \\
        -o runs/reports_yawn
"""
import os
from pathlib import Path
import argparse
import subprocess

import cv2
import numpy as np
import pandas as pd
import openvino as ov
from openvino.runtime import Tensor


# YOLOv8n face-parts classes (from the yolo-face-parts-detector project)
# Adjust if you use a different model
CLASS_NAMES = {
    0: "eye",
    1: "nose",
    2: "mouth",
    3: "eyebrow",
}


def letterbox(img, new_size=640, color=(114, 114, 114)):
    """Resize image with letterboxing to preserve aspect ratio."""
    h, w = img.shape[:2]
    scale = new_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top = (new_size - new_h) // 2
    left = (new_size - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized
    return canvas, scale, left, top


def xywh2xyxy(x, y, w, h):
    """Convert YOLO xywh normalized to pixel xyxy."""
    return [x - w/2, y - h/2, x + w/2, y + h/2]


def process_image_openvino(img, infer_request, input_tensor_name, output_tensor_name,
                           conf_thresh=0.25, iou_thresh=0.45):
    """
    Run OpenVINO inference on a single image.
    Returns list of (x1, y1, x2, y2, conf, class_id).
    """
    h, w = img.shape[:2]

    # Letterbox
    canvas, scale, pad_left, pad_top = letterbox(img, new_size=640)
    canvas = canvas.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32) / 255.0  # CHW -> NCHW, [0,1]

    # Inference
    infer_result = infer_request.infer(inputs={input_tensor_name: canvas})
    output = infer_result[output_tensor_name]  # keep batch dim for robust shape checking

    # YOLOv8 export: output shape is either (1, 8400, 8) or (1, 8, 8400)
    # We need (num_anchors, 8) where 8 = 4 box coords + 4 class scores
    # The constant dimension is 8 (box + num_classes), not 8400
    if output.shape[-1] != (4 + len(CLASS_NAMES)):  # last dim is 8400, need to transpose
        output = output.transpose(0, 2, 1)  # (1, 8400, 8)
    output = output[0]  # remove batch -> (8400, 8)

    # Parse detections — YOLOv8 has NO objectness column
    # Columns: [x, y, w, h, cls0_score, cls1_score, cls2_score, cls3_score]
    boxes = output[:, :4]
    class_scores = output[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    class_confs = class_scores.max(axis=1)

    # Filter by confidence
    mask = class_confs >= conf_thresh
    boxes = boxes[mask]
    class_confs = class_confs[mask]
    class_ids = class_ids[mask]

    # Convert to image coords
    results = []
    for box, conf, cls_id in zip(boxes, class_confs, class_ids):
        x_c, y_c, bw, bh = box
        # Scale back to original image size
        x_c = (x_c - pad_left) / scale
        y_c = (y_c - pad_top) / scale
        bw /= scale
        bh /= scale
        x1, y1, x2, y2 = xywh2xyxy(x_c, y_c, bw, bh)
        # Clip
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        results.append((x1, y1, x2, y2, float(conf), int(cls_id)))

    return results


def draw_detections(img, detections):
    """Draw bounding boxes and labels on the image. Returns (img, best_mouth_ratio)."""
    best_mouth_ratio = None
    for x1, y1, x2, y2, conf, cls_id in detections:
        label = CLASS_NAMES.get(cls_id, str(cls_id))
        color = (0, 255, 0)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        text = f"{label} {conf:.2f}"
        if label == "mouth":
            h_box = y2 - y1
            w_box = x2 - x1
            ratio = h_box / (w_box + 1e-6)
            text += f"  r={ratio:.2f}"
            if best_mouth_ratio is None or ratio > best_mouth_ratio:
                best_mouth_ratio = ratio

        cv2.putText(img, text, (int(x1), int(y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img, best_mouth_ratio


def nms(detections, iou_thresh=0.45):
    """Simple NMS on a list of (x1,y1,x2,y2,conf,cls)."""
    if not detections:
        return []
    detections = sorted(detections, key=lambda x: x[4], reverse=True)
    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)
        detections = [
            d for d in detections
            if d[5] != best[5] or iou(best[:4], d[:4]) < iou_thresh
        ]
    return keep


def iou(a, b):
    """IoU between two boxes [x1,y1,x2,y2]."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


def play_sound(path):
    """Play an audio file asynchronously without blocking."""
    for cmd in [["ffplay", "-v", "quiet", "-nodisp", "-autoexit", path],
                ["mpg123", "-q", path]]:
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except FileNotFoundError:
            continue
    print(f"WARNING: no audio player found for {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--path_model", type=str,
                        help="Path to the OpenVINO model directory (.xml)")
    parser.add_argument("-p", "--path_data", type=str,
                        help="Path to folder with images")
    parser.add_argument("-o", "--path_output", type=str,
                        default="runs/reports",
                        help="Output CSV directory")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="GPU",
                        help="Device: GPU, CPU, AUTO")
    parser.add_argument("--webcam", action="store_true",
                        help="Use webcam for real-time detection")
    parser.add_argument("--webcam_index", type=int, default=0,
                        help="Webcam device index")
    args = parser.parse_args()

    # Load model
    core = ov.Core()

    # Find .xml file
    model_dir = Path(args.path_model)
    if model_dir.is_dir():
        xml_files = list(model_dir.glob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No .xml file found in {model_dir}")
        model_xml = xml_files[0]
    else:
        model_xml = model_dir

    print(f"Loading model from {model_xml} on {args.device}...")
    compiled = core.compile_model(model_xml, args.device)

    # Get tensor names (handle unnamed tensors)
    input_tensor_name = compiled.input(0).any_name
    try:
        output_tensor_name = compiled.output(0).any_name
    except RuntimeError:
        # Output tensor has no name — use index
        output_tensor_name = compiled.outputs[0]

    # Create infer request once (reused for each frame)
    infer_request = compiled.create_infer_request()

    if args.webcam:
        cap = cv2.VideoCapture(args.webcam_index)
        if not cap.isOpened():
            print(f"ERROR: Cannot open webcam {args.webcam_index}")
            exit(1)

        SOUND_PATH = "sound/faaah.mp3"
        mouth_trigger_armed = True

        print(f"Webcam mode active. Press 'q' to quit.")
        while True:
            ret, img = cap.read()
            if not ret:
                print("ERROR: Failed to grab frame from webcam")
                break

            detections = process_image_openvino(img, infer_request, input_tensor_name,
                                                 output_tensor_name, args.conf)
            detections = nms(detections, args.iou)
            img, best_mouth_ratio = draw_detections(img, detections)

            # Hysteresis trigger: only play sound when crossing above threshold
            # after having been below
            if best_mouth_ratio is not None:
                if best_mouth_ratio > 0.9 and mouth_trigger_armed:
                    play_sound(SOUND_PATH)
                    mouth_trigger_armed = False
                elif best_mouth_ratio <= 0.9:
                    mouth_trigger_armed = True
            else:
                mouth_trigger_armed = True

            cv2.imshow("Face parts (OpenVINO)", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
    elif args.path_data:
        path_output = Path(args.path_output)
        path_output.mkdir(parents=True, exist_ok=True)
        path_report = path_output / "report.csv"

        report = pd.DataFrame(columns=["image_name", "detection", "x1", "y1", "x2", "y2"])

        image_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        files = [f for f in os.listdir(args.path_data) if f.lower().endswith(image_exts)]
        print(f"Processing {len(files)} images...")

        for i, f in enumerate(files):
            img = cv2.imread(os.path.join(args.path_data, f))
            if img is None:
                continue

            detections = process_image_openvino(img, infer_request, input_tensor_name,
                                                output_tensor_name, args.conf)
            detections = nms(detections, args.iou)

            for x1, y1, x2, y2, conf, cls_id in detections:
                label = CLASS_NAMES.get(cls_id, str(cls_id))
                report.loc[len(report)] = [f, label, int(x1), int(y1), int(x2), int(y2)]

            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{len(files)}] processed")

        report.to_csv(path_report, index=False)
        print(f"Report saved to {path_report}")
    else:
        print("ERROR: No data folder (path_data) or --webcam provided")
        exit(1)
