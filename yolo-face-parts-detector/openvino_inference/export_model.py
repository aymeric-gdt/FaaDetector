"""
Export a YOLOv8 model to OpenVINO format.
Saves to <model_name>_openvino_model/ (IR .xml + .bin)
"""
from ultralytics import YOLO
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--path_model", type=str,
                        default="yolo-face-parts-detector/models/yolov8n.pt",
                        help="Path to the YOLOv8 .pt model")
    parser.add_argument("--half", action="store_true",
                        help="Export in FP16 (smaller, faster on iGPU)")
    args = parser.parse_args()

    model = YOLO(args.path_model)
    name = args.path_model.replace(".pt", "")

    print(f"Exporting {args.path_model} to OpenVINO...")
    model.export(format="openvino", half=args.half)
    print(f"Done. Model saved to {name}_openvino_model/")
