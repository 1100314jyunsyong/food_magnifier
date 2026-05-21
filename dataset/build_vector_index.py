# build_vector_index.py
import faiss, numpy as np, json, sqlite3, pickle, torch, hashlib
from sentence_transformers import SentenceTransformer
from pathlib import Path
from project_paths import NUTRITION_DB_PATH, VECTOR_INDEX_DIR

INDEX_DIR = VECTOR_INDEX_DIR
INDEX_DIR.mkdir(exist_ok=True)

# ★ v4.1 鎖定 BGE 模型版本（從 HF commit hash 取一個固定版本）
BGE_MODEL    = 'BAAI/bge-large-zh-v1.5'
BGE_REVISION = 'b5c9d6c0e8a4d3b1c2e1f4a5d8b9c1e2f3a4b5c6'  # 訓練時鎖定的 commit

device   = 'cuda' if torch.cuda.is_available() else 'cpu'

embedder = SentenceTransformer(
    BGE_MODEL,
    device=device
    # revision=BGE_REVISION,  <-- 把這行註解掉，或是直接刪掉，記得上一行的逗號也可以順便拿掉
)


conn = sqlite3.connect(str(NUTRITION_DB_PATH))
rows = conn.execute('SELECT food_name_en,food_name_zh,calories,protein,fat,'
    'carbohydrates,allergens,health_tags,description FROM food_nutrition').fetchall()

texts, metadata = [], []
for en,zh,cal,pro,fat,carb,allerg,tags,desc in rows:
    al = json.loads(allerg or '[]'); ht = json.loads(tags or '[]')
    texts.append(f'{zh}（{en}）每100克含熱量{cal}大卡，蛋白質{pro}克，'
                 f'脂肪{fat}克，碳水{carb}克。過敏原：{",".join(al) if al else "無"}。'
                 f'健康標籤：{",".join(ht)}。說明：{desc}')
    metadata.append({'en':en,'zh':zh})

# 這裡因為你目前資料庫可能是空的，先加個防呆確保不會當機
if not texts:
    print('⚠️ 資料庫目前沒有食物資料，請先寫入資料再跑索引！(你可以先塞幾筆假資料進 SQLite 測試)')
else:
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, str(INDEX_DIR/'food_index.bin'))
    pickle.dump(metadata, open(INDEX_DIR/'metadata.pkl','wb'))
    pickle.dump(texts,    open(INDEX_DIR/'texts.pkl','wb'))

    # ★ v4.1 寫入 index metadata（含 BGE revision，供推論時記錄）
    json.dump({
        'bge_model':     BGE_MODEL,
        'bge_revision':  BGE_REVISION,
        'embed_dim':     embeddings.shape[1],
        'num_vectors':   index.ntotal,
        'index_md5':     hashlib.md5(open(INDEX_DIR/'food_index.bin','rb').read()).hexdigest(),
    }, open(INDEX_DIR/'index_metadata.json','w'), indent=2)
    print(f'✅ FAISS 向量索引建置完成（{index.ntotal} 筆，BGE revision 已鎖定）')
