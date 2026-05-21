import sqlite3
import pandas as pd
from pathlib import Path
import math
import shutil
from datetime import datetime
import os
from project_paths import NUTRITION_DB_PATH, project_path


# 改成你實際填好的檔案路徑
# 如果是 xlsx：
INPUT_PATH = Path(os.getenv("NUTRITION_INPUT_PATH", project_path("nutrition_template.csv")))

# 如果你還是 csv，就改成這行：
# INPUT_PATH = project_path("nutrition_template.csv")

DB_PATH = NUTRITION_DB_PATH


def clean_text(value, default=""):
    if pd.isna(value):
        return default
    return str(value).strip()


def clean_number(value, default=0.0):
    if pd.isna(value):
        return default

    text = str(value).strip()
    if text == "":
        return default

    try:
        number = float(text)
        if math.isnan(number):
            return default
        return number
    except Exception:
        return default


def normalize_col_name(col):
    return str(col).strip().replace("\ufeff", "").lower()


def pick_col(df, candidates, fallback_index=None):
    normalized = {normalize_col_name(c): c for c in df.columns}

    for candidate in candidates:
        key = normalize_col_name(candidate)
        if key in normalized:
            return normalized[key]

    if fallback_index is not None and fallback_index < len(df.columns):
        return df.columns[fallback_index]

    return None


def load_table(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"找不到檔案：{path}")

    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")

    raise ValueError(f"不支援的檔案格式：{suffix}，請使用 .xlsx / .xls / .csv")


def ensure_table(conn):
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS food_nutrition (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            food_name_zh TEXT,
            food_name_en TEXT UNIQUE,
            calories REAL DEFAULT 0,
            protein REAL DEFAULT 0,
            fat REAL DEFAULT 0,
            carbohydrates REAL DEFAULT 0,
            fiber REAL DEFAULT 0,
            sodium REAL DEFAULT 0,
            sugar REAL DEFAULT 0,
            allergens TEXT DEFAULT '[]',
            health_tags TEXT DEFAULT '[]',
            description TEXT,
            serving_size REAL DEFAULT 100,
            origin TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()


def get_table_columns(conn):
    cur = conn.cursor()
    rows = cur.execute("PRAGMA table_info(food_nutrition)").fetchall()
    return [row[1] for row in rows]


def main():
    print("=" * 80)
    print("🚀 開始將 Excel / CSV 營養資料匯入 nutrition.db")
    print(f"INPUT_PATH = {INPUT_PATH}")
    print(f"DB_PATH    = {DB_PATH}")
    print("=" * 80)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"找不到資料庫：{DB_PATH}")

    backup_path = DB_PATH.with_name(
        f"nutrition_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    )
    shutil.copy2(DB_PATH, backup_path)
    print(f"🛡️ 已備份原本資料庫：{backup_path}")

    df = load_table(INPUT_PATH)
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]

    print(f"📄 成功讀取資料：{len(df)} 筆")
    print(f"欄位：{list(df.columns)}")

    # 兼容不同欄位名稱
    # 你的舊模板可能是：
    # food_name, food_name, calories, protein, fat, carbohydrates, description
    # pandas 遇到重複欄位時，第二個可能會變成 food_name.1
    en_col = pick_col(
        df,
        ["food_name_en", "class_name", "en", "english_name", "food_name"],
        fallback_index=0,
    )

    zh_col = pick_col(
        df,
        ["food_name_zh", "food_name_tw", "zh", "chinese_name", "中文名", "food_name.1"],
        fallback_index=1 if len(df.columns) > 1 else None,
    )

    calories_col = pick_col(df, ["calories", "kcal", "熱量", "大卡"])
    protein_col = pick_col(df, ["protein", "蛋白質"])
    fat_col = pick_col(df, ["fat", "脂肪"])
    carbs_col = pick_col(df, ["carbohydrates", "carbohydrate", "carbs", "碳水", "碳水化合物"])
    fiber_col = pick_col(df, ["fiber", "膳食纖維", "纖維"])
    sodium_col = pick_col(df, ["sodium", "鈉"])
    sugar_col = pick_col(df, ["sugar", "糖"])
    allergens_col = pick_col(df, ["allergens", "過敏原"])
    health_tags_col = pick_col(df, ["health_tags", "健康標籤"])
    description_col = pick_col(df, ["description", "說明", "備註", "note"])
    serving_size_col = pick_col(df, ["serving_size", "份量", "每份克數"])
    origin_col = pick_col(df, ["origin", "來源"])

    if en_col is None:
        raise ValueError("找不到英文食物名稱欄位，至少需要 food_name_en / food_name / class_name 其中一個。")

    conn = sqlite3.connect(DB_PATH)
    ensure_table(conn)
    cur = conn.cursor()

    table_cols = set(get_table_columns(conn))

    updated = 0
    inserted = 0
    skipped = 0

    for _, row in df.iterrows():
        food_name_en = clean_text(row[en_col])

        if not food_name_en:
            skipped += 1
            continue

        food_name_zh = clean_text(row[zh_col], food_name_en) if zh_col else food_name_en

        values = {
            "food_name_en": food_name_en,
            "food_name_zh": food_name_zh,
            "calories": clean_number(row[calories_col]) if calories_col else 0.0,
            "protein": clean_number(row[protein_col]) if protein_col else 0.0,
            "fat": clean_number(row[fat_col]) if fat_col else 0.0,
            "carbohydrates": clean_number(row[carbs_col]) if carbs_col else 0.0,
            "fiber": clean_number(row[fiber_col]) if fiber_col else 0.0,
            "sodium": clean_number(row[sodium_col]) if sodium_col else 0.0,
            "sugar": clean_number(row[sugar_col]) if sugar_col else 0.0,
            "allergens": clean_text(row[allergens_col], "[]") if allergens_col else "[]",
            "health_tags": clean_text(row[health_tags_col], "[]") if health_tags_col else "[]",
            "description": clean_text(row[description_col], "營養資訊待更新") if description_col else "營養資訊待更新",
            "serving_size": clean_number(row[serving_size_col], 100.0) if serving_size_col else 100.0,
            "origin": clean_text(row[origin_col], "nutrition_template") if origin_col else "nutrition_template",
        }

        usable = {k: v for k, v in values.items() if k in table_cols}

        exists = cur.execute(
            "SELECT id FROM food_nutrition WHERE food_name_en = ?",
            (food_name_en,),
        ).fetchone()

        if exists:
            update_cols = [k for k in usable.keys() if k != "food_name_en"]

            sql = (
                "UPDATE food_nutrition SET "
                + ", ".join(f"{col} = ?" for col in update_cols)
                + " WHERE food_name_en = ?"
            )

            params = [usable[col] for col in update_cols] + [food_name_en]
            cur.execute(sql, params)
            updated += 1

        else:
            cols = list(usable.keys())
            placeholders = ", ".join(["?"] * len(cols))

            sql = f"""
                INSERT INTO food_nutrition ({", ".join(cols)})
                VALUES ({placeholders})
            """

            cur.execute(sql, [usable[col] for col in cols])
            inserted += 1

    conn.commit()
    conn.close()

    print("=" * 80)
    print("✅ nutrition.db 更新完成")
    print(f"更新：{updated} 筆")
    print(f"新增：{inserted} 筆")
    print(f"跳過：{skipped} 筆")
    print("=" * 80)


if __name__ == "__main__":
    main()
