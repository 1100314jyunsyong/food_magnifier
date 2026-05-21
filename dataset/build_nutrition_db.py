# build_nutrition_db.py
import sqlite3, json
from project_paths import NUTRITION_DB_PATH

DB_PATH = NUTRITION_DB_PATH
conn = sqlite3.connect(DB_PATH); cur = conn.cursor()

# 建立第一張表：食物營養知識庫
cur.execute('''CREATE TABLE IF NOT EXISTS food_nutrition (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    food_name_zh TEXT NOT NULL, food_name_en TEXT NOT NULL,
    calories REAL, protein REAL, fat REAL,
    carbohydrates REAL, fiber REAL, sodium REAL, sugar REAL,
    allergens TEXT, health_tags TEXT, description TEXT,
    serving_size REAL DEFAULT 100, origin TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)''')

# 建立第二張表：v4.1 推論紀錄 v2（補強：分段 latency + token + 模型版本）
cur.execute('''CREATE TABLE IF NOT EXISTS inference_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    -- 偵測結果
    detected_foods TEXT, yolo_confs TEXT,
    -- RAG 內容
    rag_context TEXT, llm_prompt TEXT, llm_response TEXT,
    -- ★ v4.1 新增：分段 latency（毫秒）
    yolo_ms      INTEGER,
    embed_ms     INTEGER,
    faiss_ms     INTEGER,
    sql_ms       INTEGER,
    llm_ms       INTEGER,
    total_ms     INTEGER,
    -- ★ v4.1 新增：token 用量
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    -- ★ v4.1 新增：可追溯欄位
    yolo_model_sha   TEXT,
    ollama_model     TEXT,
    bge_revision     TEXT,
    api_version      TEXT,
    -- ★ v4.1 新增：降級標記
    degraded         INTEGER DEFAULT 0,
    error_message    TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)''')
cur.execute('CREATE INDEX IF NOT EXISTS idx_log_created ON inference_log(created_at DESC)')
conn.commit(); print('✅ 資料庫建置完成（inference_log v2）')
