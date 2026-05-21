from collections import Counter

import cv2
import matplotlib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from ultralytics import YOLO

from project_paths import project_path


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    model = YOLO(str(project_path("runs", "food_total_60", "weights", "best.pt")))
    class_names = model.names

    test_img_dir = project_path("dataset", "split_dataset", "test", "images")
    test_lbl_dir = project_path("dataset", "split_dataset", "test", "labels")
    error_dir = project_path("error_cases")
    error_dir.mkdir(exist_ok=True)

    y_true, y_pred, paths = [], [], []

    for img_path in sorted(test_img_dir.glob("*.jpg")):
        lbl_path = test_lbl_dir / img_path.with_suffix(".txt").name
        if not lbl_path.exists():
            continue

        with open(lbl_path, "r", encoding="utf-8") as f:
            y_true.append(int(f.readline().split()[0]))
        paths.append(img_path)

        result = model.predict(str(img_path), verbose=False, device=0)
        boxes = result[0].boxes
        y_pred.append(int(boxes.cls[0].item()) if boxes and len(boxes) else -1)

    valid = [(t, p, path) for t, p, path in zip(y_true, y_pred, paths) if p != -1]
    if not valid:
        print("No valid predictions found.")
        return

    vt, vp, valid_paths = zip(*valid)
    labels = sorted(set(vt) | set(vp))
    display_labels = [class_names[i] for i in labels]

    report = classification_report(
        vt,
        vp,
        labels=labels,
        target_names=display_labels,
        digits=4,
        zero_division=0,
    )

    with open(project_path("classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Macro F1: {f1_score(vt, vp, average='macro'):.4f}")

    cm = confusion_matrix(vt, vp, labels=labels)
    fig, ax = plt.subplots(figsize=(20, 18))
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
        ax=ax,
        xticks_rotation=90,
    )
    plt.title("YOLOv8 Confusion Matrix")
    plt.tight_layout()
    plt.savefig(project_path("confusion_matrix_hires.png"), dpi=150)
    plt.close(fig)

    errors = [(t, p, path) for t, p, path in zip(vt, vp, valid_paths) if t != p]
    top_errors = Counter(
        (class_names[t], class_names[p]) for t, p, _ in errors
    ).most_common(10)

    df = pd.DataFrame(
        [
            {"True_Label": true_label, "Predicted_As": pred_label, "Error_Count": count}
            for (true_label, pred_label), count in top_errors
        ]
    )
    df.to_csv(error_dir / "top_errors.csv", index=False, encoding="utf-8-sig")

    for i, (true_id, pred_id, img_path) in enumerate(errors[:20]):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cv2.putText(
            img,
            f"T:{class_names[true_id]} P:{class_names[pred_id]}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        cv2.imwrite(str(error_dir / f"error_{i:03d}.jpg"), img)

    print(f"Analysis complete. Check reports under: {project_path()}")


if __name__ == "__main__":
    main()
