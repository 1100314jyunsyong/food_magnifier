import sqlite3

import pandas as pd

from project_paths import NUTRITION_DB_PATH, project_path


CLASSES_PATH = project_path("dataset", "labes", "classes.txt")
DB_PATH = NUTRITION_DB_PATH
CSV_OUTPUT = project_path("nutrition_template.csv")


def main() -> None:
    if not CLASSES_PATH.exists():
        print(f"classes.txt not found: {CLASSES_PATH}")
        return

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()

    records_for_csv = []
    inserted_count = 0

    for en_name in classes:
        zh_name = en_name
        cur.execute("SELECT id FROM food_nutrition WHERE food_name_en = ?", (en_name,))

        if not cur.fetchone():
            cur.execute(
                """
                INSERT INTO food_nutrition
                (food_name_en, food_name_zh, calories, protein, fat, carbohydrates,
                 allergens, health_tags, description)
                VALUES (?, ?, 0, 0, 0, 0, '[]', '[]', '')
                """,
                (en_name, zh_name),
            )
            inserted_count += 1

        records_for_csv.append(
            {
                "food_name_en": en_name,
                "food_name_zh": zh_name,
                "calories": 0,
                "protein": 0,
                "fat": 0,
                "carbohydrates": 0,
                "description": "",
            }
        )

    conn.commit()
    conn.close()

    pd.DataFrame(records_for_csv).to_csv(
        CSV_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Inserted {inserted_count} new rows into {DB_PATH}")
    print(f"Nutrition template written to {CSV_OUTPUT}")


if __name__ == "__main__":
    main()
