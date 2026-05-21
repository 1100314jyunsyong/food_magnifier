import hashlib
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


DETECTOR_VERSION = "rgb-input-v1"


class FoodDetector:
    def __init__(self, model_path: str):
        self.model_path = str(model_path)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"YOLO model file not found: {self.model_path}")

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(self.model_path)

        with open(self.model_path, "rb") as f:
            self.model_sha = hashlib.sha256(f.read()).hexdigest()[:16]

        print(
            f"YOLO loaded on {self.device}; "
            f"sha={self.model_sha}; detector={DETECTOR_VERSION}"
        )

    def detect_and_classify(self, img_np: np.ndarray) -> list[dict]:
        if img_np is None:
            return []

        if not isinstance(img_np, np.ndarray):
            img_np = np.array(img_np)

        if img_np.ndim == 2:
            img_np = np.stack([img_np, img_np, img_np], axis=-1)

        if img_np.ndim == 3 and img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]

        if img_np.ndim == 3 and img_np.shape[2] == 3:
            img_for_yolo = img_np[:, :, ::-1].copy()
        else:
            img_for_yolo = img_np

        results = self.model.predict(
            source=img_for_yolo,
            conf=0.25,
            imgsz=640,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        detections = []
        names = self.model.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            if isinstance(names, dict):
                food_name = names.get(cls_id, str(cls_id))
            else:
                food_name = names[cls_id] if cls_id < len(names) else str(cls_id)

            detections.append(
                {
                    "food_name": food_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(float(x), 2) for x in xyxy],
                    "class_id": cls_id,
                }
            )

        return sorted(detections, key=lambda item: item["confidence"], reverse=True)
