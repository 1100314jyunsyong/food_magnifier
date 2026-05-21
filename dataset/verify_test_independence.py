import json
import hashlib
from pathlib import Path
from project_paths import project_path

if __name__ == '__main__':
    # 0. 設定正確的本機端 E 槽路徑
    manifest_path = project_path('dataset', 'split_dataset', 'dataset_split_manifest.json')
    test_images_dir = project_path('dataset', 'split_dataset', 'test', 'images')

    print("🔍 開始驗證測試集獨立性 (Data Integrity Check)...")

    # 防呆機制：確保檔案與資料夾存在
    if not manifest_path.exists():
        print(f"❌ 錯誤：找不到指紋紀錄檔 {manifest_path}")
        exit()
    if not test_images_dir.exists():
        print(f"❌ 錯誤：找不到測試集圖片資料夾 {test_images_dir}")
        exit()

    # 1. 讀取當初切分資料時留下的「指紋紀錄檔」
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    # 2. 去現場把現在的測試集檔案全部掃一遍
    test_stems = sorted(p.stem for p in test_images_dir.glob('*.jpg'))
    
    if not test_stems:
        print("❌ 錯誤：測試集資料夾內沒有任何 JPG 圖片！")
        exit()

    # 3. 幫現在的測試集計算出一個最新的 MD5 指紋
    actual_md5 = hashlib.md5(','.join(test_stems).encode()).hexdigest()

    # 4. 對答案 (改用 if-else 處理，比直接 assert 報錯更優雅)
    expected = manifest['test']['stems_md5']
    
    if actual_md5 == expected:
        # 5. 印出成功訊息
        print(f'✅ Test set 獨立性驗證通過！考卷絕對乾淨，沒有被偷看過。')
        print(f'   檔案數：{len(test_stems)}')
        print(f'   MD5 指紋：{actual_md5}')
        print(f'   切分時 SEED：{manifest.get("seed", "未記錄")}')
    else:
        print('❌ 嚴重警告：Test set 已被竄改或重新切分！')
        print(f'   預期的安全指紋: {expected}')
        print(f'   現在的實際指紋: {actual_md5}')
        print('   建議：請勿採用這次的評估分數，並重新檢查資料切分流程。')
