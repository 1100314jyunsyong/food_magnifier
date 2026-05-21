from ultralytics import YOLO
import json
from project_paths import project_path

# 1. 加上 Windows 多執行緒安全閥 (必須放在最外層)
if __name__ == '__main__':
    
    # 2. 載入我們剛訓練好的模型權重
    model = YOLO(str(project_path('runs', 'food_total_60', 'weights', 'best.pt')))

    # 3. 啟動驗證模式 (Validation)
    print("🚀 啟動模型期末考，開始批改考卷...")
    metrics = model.val(
        data=str(project_path('dataset', 'food_dataset.yaml')),
        split='test',
        imgsz=640,
        batch=4,
        device=0,       # 繼續用你的 1050 Ti
        workers=2,      # 限制工人數量，減輕 Windows 排程壓力
        verbose=True,
        save_json=True,
        plots=True,
        conf=0.25,
        iou=0.5,
    )

    # 4. 提取精準度 (Precision) 與召回率 (Recall)
    P, R = metrics.box.mp, metrics.box.mr

    # 5. 計算 F1 Score
    F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0

    # 6. 整理成報表並存檔
    report = {
        'mAP50':     metrics.box.map50,
        'mAP50_95':  metrics.box.map,
        'precision': P,
        'recall':    R,
        'f1':        F1,
        'targets':   {'mAP50': 0.75, 'f1': 0.70},
    }

    with open(project_path('eval_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print("\n=== 🎯 模型期末考成績單 ===")
    for k, v in report.items():
        if isinstance(v, float):
            print(f'{k:12s}: {v:.4f}')
