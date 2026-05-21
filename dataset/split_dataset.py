import shutil, random, hashlib, json
from pathlib import Path
from sklearn.model_selection import train_test_split
from project_paths import project_path

# --- 1. 路徑設定區 ---
DATA_ROOT  = project_path('dataset')
LBL_DIR    = DATA_ROOT / 'labes'
OUT_DIR    = DATA_ROOT / 'split_dataset' 

IMG_SOURCES = [
    project_path('raw_datasets', 'UECFOOD256'),
    project_path('dataset', 'dataset_practice')
]

# --- 2. SOP 標準參數設定 ---
SEED       = 42                 # 固定 seed 確保可重現 [cite: 48]
RATIO      = (0.70, 0.15, 0.15) # train / val / test 比例 [cite: 48]
random.seed(SEED)

print("🔍 [1/3] 正在建立圖片通訊錄...")
img_dict = {}
for src in IMG_SOURCES:
    for img_path in src.rglob('*'):
        if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            img_dict[img_path.stem] = img_path

print("🧠 [2/3] 正在進行聰明配對（處理 uec_ 前綴）...")
samples = []
for lbl in sorted(LBL_DIR.glob('*.txt')):
    if lbl.name == 'classes.txt':
        continue
        
    label_stem = lbl.stem # 可能是 "uec_123" 或 "螢幕擷取畫面..."
    
    # 🌟 邏輯判斷：拔掉 uec_ 來找圖片
    if label_stem.startswith('uec_'):
        img_search_key = label_stem[4:] 
    else:
        img_search_key = label_stem
        
    if img_search_key in img_dict:
        with open(lbl, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]
        if not lines: continue
        primary_cls = int(lines[0].split()[0])
        
        # 綁定：(標籤原始檔名, 類別, 真實找到的圖片路徑)
        samples.append((label_stem, primary_cls, img_dict[img_search_key]))
    else:
        print(f"⚠️ 找不到對應圖片 (搜尋鍵: {img_search_key})，已跳過。")

stems = [s[0] for s in samples]
labels = [s[1] for s in samples]
img_paths = {s[0]: s[2] for s in samples} 

print(f"🎯 成功完美配對 {len(stems)} 組圖文！開始依照比例切分...")

# --- 3. Stratified split (分層切分) ---
train_stems, temp_stems, train_y, temp_y = train_test_split(
    stems, labels, test_size=(1-RATIO[0]), random_state=SEED, stratify=labels) 
val_size = RATIO[1] / (RATIO[1] + RATIO[2]) 
val_stems, test_stems, _, _ = train_test_split(
    temp_stems, temp_y, test_size=(1-val_size), random_state=SEED, stratify=temp_y) 

print("🚚 [3/3] 開始搬移檔案並統一命名（這會花點時間）...")
for split_name, stems_list in [('train',train_stems),('val',val_stems),('test',test_stems)]:
    for sub in ['images','labels']:
        (OUT_DIR / split_name / sub).mkdir(parents=True, exist_ok=True) 
    
    for stem in stems_list:
        actual_img_path = img_paths[stem]
        
        # 🌟 關鍵改名魔法：強制讓圖片檔名叫作 stem (例如 uec_123) 加上原本的副檔名
        new_img_name = f"{stem}{actual_img_path.suffix}"
        
        # 複製時直接改名
        shutil.copy(actual_img_path, OUT_DIR/split_name/'images'/new_img_name) 
        shutil.copy(LBL_DIR/f'{stem}.txt', OUT_DIR/split_name/'labels') 

# --- 4. 產出防偽證明 (Manifest) ---
manifest = {
    'seed': SEED, 'ratio': RATIO,
    'train': {'count':len(train_stems), 'stems_md5': hashlib.md5(
        ','.join(sorted(train_stems)).encode()).hexdigest()}, 
    'val':   {'count':len(val_stems),   'stems_md5': hashlib.md5(
        ','.join(sorted(val_stems)).encode()).hexdigest()}, 
    'test':  {'count':len(test_stems),  'stems_md5': hashlib.md5(
        ','.join(sorted(test_stems)).encode()).hexdigest()}, 
}
json.dump(manifest, open(OUT_DIR/'dataset_split_manifest.json','w'), indent=2) 

print(f'\n🎉 切分與檔案改名大功告成！')
print(f'Train (訓練): {len(train_stems)} 張 | Val (驗證): {len(val_stems)} 張 | Test (測試): {len(test_stems)} 張')
