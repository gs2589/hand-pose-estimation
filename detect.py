import os
import time

import cv2
import torch
from ultralytics import YOLO

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

WEIGHTS_PATH = "./runs/pose/train/weights/best.pt"
FAILED_OUTPUT = "./runs/pose/predict/failed_attempt.mp4"
SUCCESS_OUTPUT = "./runs/pose/predict/successful_attempt.mp4"


def record_inference_run(weights_path, output_filename):
    if os.path.exists(weights_path):
        print(f"Loading custom optimized model weights from: {weights_path}")
        model = YOLO(weights_path)
    else:
        print(f"Custom weights absent at '{weights_path}'. Loading generic base pretrained model...")
        model = YOLO("yolo26n-pose.pt")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("CRITICAL ERROR: Cannot interface with webcam hardware index.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_filename, fourcc, 30, (frame_width, frame_height))

    print(f"VIDEO RECORDER STARTED -> Target Path: {output_filename}")
    print("Recording will automatically close after 8 seconds. Press 'q' to abort early...")

    start_time = time.time()
    while (time.time() - start_time) < 8.0:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = model.predict(rgb_frame, imgsz=640, device=device, verbose=False, conf=0.25)

        annotated_frame = results[0].plot()
        out.write(annotated_frame)
        cv2.imshow("YOLOv26 Live Stream Video Recorder", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"RECORDING COMPLETE: File saved successfully to {output_filename}\n")


def main():
    print(f"CRITICAL RESOURCE ALLOCATION -> Active Hardware Device: {device.upper()}")

    if os.path.exists(WEIGHTS_PATH):
        print("Fine-tuned weights found. Recording successful tracking attempt...")
        record_inference_run(WEIGHTS_PATH, SUCCESS_OUTPUT)
    else:
        print("No fine-tuned weights found. Recording baseline attempt with pretrained model...")
        record_inference_run(WEIGHTS_PATH, FAILED_OUTPUT)


if __name__ == "__main__":
    main()
