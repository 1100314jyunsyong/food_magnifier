# verify_no_leakage.py
from pathlib import Path
from project_paths import project_path

# 指向我們剛才切分好的乾淨陣地
OUT_DIR = project_path('dataset', 'split_dataset')

# 把 train, val, test 裡面的圖片檔名 (不含副檔名) 收集成無重複的集合 (Set)
splits = {s: set(p.stem for p in (OUT_DIR/s/'images').glob('*.*') if p.suffix.lower() in ['.jpg', '.png'])
          for s in ['train','val','test']}

# 利用集合的「交集(&)」功能，找出重疊的犯人
tv = splits['train'] & splits['val']
tt = splits['train'] & splits['test']
vt = splits['val']   & splits['test']

if tv or tt or vt:
    print(f'❌ 糟糕！Leakage 發現：train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}')
    raise SystemExit(1)
else:
    print('✅ 太棒了！無 Leakage：三個 split 完全互斥，沒有任何一張圖片同時出現在兩個地方！')
    print(f"   Train 數量: {len(splits['train'])}")
    print(f"   Val 數量:   {len(splits['val'])}")
    print(f"   Test 數量:  {len(splits['test'])}")
