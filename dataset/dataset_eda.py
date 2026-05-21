import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from project_paths import project_path

# 指向你的練習區
LABEL_DIR   = project_path('dataset', 'labes')
# 這裡注意你的 classes.txt 的實際位置，根據你剛才的截圖它在 dataset 底下
CLASS_NAMES = open(project_path('dataset', 'labes', 'classes.txt'), encoding='utf-8').read().splitlines()

records = []
for lbl in LABEL_DIR.glob('*.txt'):
    # 防呆：跳過不是座標的文字檔
    if lbl.name == 'classes.txt': 
        continue
        
    for line in open(lbl):
        p = line.strip().split()
        if len(p) == 5:
            records.append({
                'class_id': int(p[0]),
                'class_name': CLASS_NAMES[int(p[0])],
                'bbox_area': float(p[3]) * float(p[4]),
                'file': lbl.stem
            })

df = pd.DataFrame(records)

if len(df) == 0:
    print("❌ 沒有找到任何標註資料！")
else:
    cc = df['class_name'].value_counts()
    print("\n=== 📊 資料集分佈統計 ===")
    print(cc.to_string())
    print(f'總樣本：{len(df)} 個食物框 | 最少：{cc.idxmin()} ({cc.min()}個)')

    underrep = cc[cc < 200]
    if len(underrep): 
        print(f'\n⚠️ 警告：以下類別資料不足 200 張 (依 SOP 規定可能影響訓練效果)：')
        print(underrep.to_string())

    # 繪製統計長條圖
    # 繪製統計長條圖
    # 秘訣 1：把畫布寬度拉長一倍 (從 8 改成 16)，給標籤多一點空間
    plt.figure(figsize=(16,6))
    sns.barplot(x=cc.index, y=cc.values)
    
    # 秘訣 2：強制把 X 軸的文字轉 90 度「站直」，並且縮小字體避免重疊
    plt.xticks(rotation=90, fontsize=8)

    plt.axhline(200, color='red', linestyle='--', label='建議下限 (200)')
    plt.title('Food Dataset Class Distribution')
    plt.legend()
    plt.tight_layout()
    
    # 存檔
    save_path = project_path('dataset', 'dataset_practice', 'class_distribution.png')
    plt.savefig(save_path, dpi=150)
    print(f'\n✅ 分析圖表已存檔至：{save_path}')
