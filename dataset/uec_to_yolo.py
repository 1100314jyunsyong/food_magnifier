import cv2
from pathlib import Path
from project_paths import project_path

def convert_to_yolo(size, box):
    """
    這就是我們的轉換數學核心！
    size: (圖片寬度, 圖片高度)
    box: (左上x, 左上y, 右下x, 右下y)
    """
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    
    # 計算中心點
    x_center = (box[0] + box[2]) / 2.0
    y_center = (box[1] + box[3]) / 2.0
    
    # 計算寬高
    width = box[2] - box[0]
    height = box[3] - box[1]
    
    # 乘上比例係數，變成 0~1 的小數
    x = x_center * dw
    w = width * dw
    y = y_center * dh
    h = height * dh
    
    return (x, y, w, h)

# ⚠️ 注意：這裡請確認你的解壓縮路徑是否正確！
UEC_DIR = project_path('raw_datasets', 'UECFOOD256')
# 這是我們轉換後要放進去的新家
OUT_LBL_DIR = project_path('dataset', 'labes')
OUT_LBL_DIR.mkdir(parents=True, exist_ok=True)

print("🚀 開始執行 UECFOOD-256 標籤轉換...")
success_count = 0

# UECFOOD 的結構通常是 1~256 的數字資料夾
for category_folder in UEC_DIR.iterdir():
    if not category_folder.is_dir() or not category_folder.name.isdigit():
        continue
        
    class_id = int(category_folder.name) - 1 # 讓類別從 0 開始算
    bb_info_path = category_folder / 'bb_info.txt'
    
    if not bb_info_path.exists():
        continue
        
    # 讀取這個類別的 bb_info.txt
    lines = bb_info_path.read_text().strip().split('\n')
    # 第一行通常是標題 (img_id x1 y1 x2 y2)，我們跳過它
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) < 5: continue
        
        img_name = parts[0] + '.jpg'
        img_path = category_folder / img_name
        
        # 為了知道圖片的真實長寬，我們得稍微偷瞄一下圖片
        if not img_path.exists(): continue
        img = cv2.imread(str(img_path))
        if img is None: continue
        
        h, w, _ = img.shape
        
        # 抓出絕對座標
        x1 = float(parts[1])
        y1 = float(parts[2])
        x2 = float(parts[3])
        y2 = float(parts[4])
        
        # 呼叫上面的翻譯公式
        yolo_x, yolo_y, yolo_w, yolo_h = convert_to_yolo((w, h), (x1, y1, x2, y2))
        
        # 寫入成我們熟悉的 YOLO .txt 檔案
        out_txt = OUT_LBL_DIR / f"uec_{parts[0]}.txt"
        with open(out_txt, 'a') as f:
            f.write(f"{class_id} {yolo_x:.6f} {yolo_y:.6f} {yolo_w:.6f} {yolo_h:.6f}\n")
            
        success_count += 1
        if success_count % 1000 == 0:
            print(f"✅ 已成功轉換 {success_count} 個標籤...")

print(f"🎉 轉換大功告成！總共產出了 {success_count} 個 YOLO 格式標籤。")
