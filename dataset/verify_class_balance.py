# verify_class_balance.py
import pandas as pd
from pathlib import Path
from project_paths import project_path

OUT_DIR = project_path('dataset', 'split_dataset')

def primary_class_distribution(split):
    counts = {}
    # 去掃描對應的 labels 資料夾
    for lbl in (OUT_DIR/split/'labels').glob('*.txt'):
        if lbl.name == 'classes.txt': continue
        with open(lbl, 'r', encoding='utf-8') as f:
            first = f.readline().strip()
        if first:
            cls = int(first.split()[0])
            counts[cls] = counts.get(cls,0) + 1
    return pd.Series(counts).sort_index()

# 把三個資料夾的統計結果合併成一張表，遇到沒東西的補 0
df = pd.DataFrame({s: primary_class_distribution(s) for s in ['train','val','test']}).fillna(0)

# 計算百分比
df['train_pct'] = df['train'] / df['train'].sum() * 100
df['val_pct']   = df['val']   / df['val'].sum()   * 100
df['test_pct']  = df['test']  / df['test'].sum()  * 100

# 計算最大誤差 (百分比的最大值減最小值)
df['max_diff']  = df[['train_pct','val_pct','test_pct']].max(axis=1) - \
                  df[['train_pct','val_pct','test_pct']].min(axis=1)

pd.options.display.float_format = '{:.2f}%'.format
print("\n=== 📊 各資料集類別比例分佈表 ===")
print(df[['train', 'val', 'test', 'train_pct', 'val_pct', 'test_pct', 'max_diff']].to_string())

if df['max_diff'].max() > 5.0:
    print('\n⚠️ 警告：某些類別在三組中比例差異 > 5%，stratified 切分可能受到極端資料影響。')
else:
    print('\n✅ 完美過關：類別分佈一致（最大差異皆 < 5%）！')
    
df.to_csv(project_path('dataset', 'split_class_balance.csv'))
