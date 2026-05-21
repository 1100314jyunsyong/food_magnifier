from ultralytics import YOLO
from pathlib import Path
from project_paths import project_path

YOLO_PATH = project_path("runs", "food_total_60", "weights", "best.pt")
IMG_PATH = project_path("tests", "fixtures", "pizza_test.jpg")
OUT_DIR = project_path("tests", "debug_outputs")

OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print(f"YOLO_PATH = {YOLO_PATH}")
print(f"YOLO exists = {YOLO_PATH.exists()}")
print(f"IMG_PATH = {IMG_PATH}")
print(f"IMG exists = {IMG_PATH.exists()}")

model = YOLO(str(YOLO_PATH))

print("=" * 80)
print("模型類別 names：")
print(model.names)

for conf in [0.5, 0.25, 0.1, 0.05, 0.01]:
    print("=" * 80)
    print(f"測試 conf = {conf}")

    results = model.predict(
        source=str(IMG_PATH),
        conf=conf,
        imgsz=640,
        save=True,
        project=str(OUT_DIR),
        name=f"conf_{conf}",
        exist_ok=True,
        verbose=False,
    )

    r = results[0]
    boxes = r.boxes

    print(f"boxes count = {len(boxes)}")

    if len(boxes) == 0:
        print("沒有偵測到任何物件")
        continue

    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0])
        cls_name = model.names.get(cls_id, str(cls_id))
        confidence = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()

        print(
            f"[{i}] class_id={cls_id}, "
            f"class_name={cls_name}, "
            f"conf={confidence:.4f}, "
            f"xyxy={xyxy}"
        )

print("=" * 80)
print(f"標註圖片輸出位置：{OUT_DIR}")
