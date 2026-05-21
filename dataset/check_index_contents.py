import pickle
import json
import faiss
from pathlib import Path
from project_paths import VECTOR_INDEX_DIR

# === 請確認你的路徑 ===
INDEX_DIR = VECTOR_INDEX_DIR

def main():
    print("📦 開始開箱 FAISS 向量索引資料夾...\n")

    # 1. 查看 JSON (身分證)
    print("【1. index_metadata.json 內容】")
    with open(INDEX_DIR / 'index_metadata.json', 'r', encoding='utf-8') as f:
        meta_json = json.load(f)
        print(json.dumps(meta_json, indent=2, ensure_ascii=False))
    print("-" * 40)

    # 2. 查看 texts.pkl (餵給 LLM 的白話文知識)
    print("【2. texts.pkl 內容 (僅顯示前 3 筆)】")
    with open(INDEX_DIR / 'texts.pkl', 'rb') as f:
        texts = pickle.load(f)
        print(f"總共有 {len(texts)} 筆文字。")
        for i, text in enumerate(texts[:3]):
            print(f"[{i+1}] {text}")
    print("-" * 40)

    # 3. 查看 metadata.pkl (中英文對照表)
    print("【3. metadata.pkl 內容 (僅顯示前 3 筆)】")
    with open(INDEX_DIR / 'metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
        print(f"總共有 {len(metadata)} 筆對照資料。")
        for i, meta in enumerate(metadata[:3]):
            print(f"[{i+1}] {meta}")
    print("-" * 40)

    # 4. 查看 food_index.bin (FAISS 本體)
    print("【4. food_index.bin 內容】")
    index = faiss.read_index(str(INDEX_DIR / 'food_index.bin'))
    print(f"這是一個 FAISS 索引檔。")
    print(f"裡面總共儲存了 {index.ntotal} 筆食物向量記憶。")
    print(f"每個食物都被轉換成了 {index.d} 維度的超級陣列！")
    print("(※ 向量本身是一堆數字，就不印出來傷眼了)")
    print("-" * 40)

if __name__ == '__main__':
    main()
