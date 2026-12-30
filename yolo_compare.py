"""Option B for RESEARCH.md: fine-tune YOLO11n and score it with the same code as Option A.

Run in Google Colab with a GPU:  pip install ultralytics && python yolo_compare.py
"""
import time

from ultralytics import YOLO

import evaluate
from shelf import CLASSES


def main():
    model = YOLO("yolo11n.pt")  # pretrained on everyday photos
    start = time.time()
    model.train(data=str(evaluate.DATA / "data.yaml"), epochs=30, imgsz=640, batch=16, seed=0)
    print(f"training minutes     {(time.time() - start) / 60:.1f}")

    best = YOLO(model.trainer.best)

    def detect_with_yolo(image_path):
        # CPU, so the time per photo can be compared with Option A
        result = best.predict(image_path, conf=0.001, device="cpu", verbose=False)[0]
        return [{"label": CLASSES[int(box.cls)], "box": box.xyxy[0].tolist(), "score": float(box.conf)}
                for box in result.boxes]

    print("\n=== YOLO11n on the 50 kept-aside photos ===")
    evaluate.main(detect_with_yolo)


if __name__ == "__main__":
    main()
