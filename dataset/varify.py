from pathlib import Path
from project_paths import project_path

# 這裡是資深工程師幫你設定好的「練習區」路徑
LABEL_DIR = project_path('dataset', 'labes')
CLASS_NAMES = open(project_path('dataset', 'labes', 'classes.txt'), encoding='utf-8').read().splitlines()

errs = 0
for lbl in LABEL_DIR.glob('*.txt'):
    if lbl.name == 'classes.txt':
        continue
    for ln, line in enumerate(open(lbl), 1):
        parts = line.strip().split()
        
        # 檢查 1：每一行是不是剛好 5 個數值 
        if len(parts) != 5: 
            errs += 1
            print(f"❌ 格式錯誤 {lbl.name}: 不是 5 個數字")
            continue
            
        cls, cx, cy, bw, bh = map(float, parts)
        
        # 檢查 2：類別 ID 是否超出 classes.txt 的範圍 
        if int(cls) >= len(CLASS_NAMES): 
            errs += 1
            print(f"❌ 類別錯誤 {lbl.name}: 找不到對應的食物代號")
            
        # 檢查 3：中心座標 cx, cy 是否落在 0 到 1 的合法比例之間 
        if not (0 <= cx <= 1 and 0 <= cy <= 1): 
            errs += 1
            print(f"❌ 座標錯誤 {lbl.name}: 中心點超出圖片範圍")
            
        # 檢查 4：寬高 bw, bh 的數值是否落在 0 到 1 的合法比例之間 
        if bw <= 0 or bh <= 0 or bw > 1: 
            errs += 1
            print(f"❌ 尺寸錯誤 {lbl.name}: 寬高比例不合法")

if errs == 0:
    print('✅ 完美！標籤格式全部正確，沒有任何錯誤！')
else:
    print(f'總共揪出錯誤數：{errs}')
