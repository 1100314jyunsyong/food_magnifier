from typing import Any


def _format_nutrition(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "資料庫目前沒有找到對應的營養資料，請用保守語氣推估並明確提醒可能有誤差。"

    lines = []
    for row in rows:
        name = row.get("food_name_zh") or row.get("food_name_en") or "未知食物"
        calories = row.get("calories", 0)
        protein = row.get("protein", 0)
        fat = row.get("fat", 0)
        carbs = row.get("carbohydrates") or row.get("carbs") or 0
        sodium = row.get("sodium", 0)
        lines.append(
            f"- {name}: {calories} kcal, protein {protein} g, fat {fat} g, "
            f"carbs {carbs} g, sodium {sodium} mg"
        )
    return "\n".join(lines)


def _format_retrieved_docs(docs: list[dict[str, Any]]) -> str:
    if not docs:
        return "沒有額外檢索資料。"
    return "\n".join(f"[{i}] {doc.get('text', '')[:300]}" for i, doc in enumerate(docs[:2], 1))


def build_cot_prompt(
    detected_foods: list[str],
    db_nutrition: list[dict[str, Any]],
    retrieved_docs: list[dict[str, Any]],
    user_query: str,
) -> str:
    foods = "、".join(detected_foods)
    query = user_query or "請分析這張餐點的營養重點與健康建議。"

    return f"""
你是食物營養分析助理。請根據食物辨識結果、營養資料與檢索內容，用繁體中文回答。

重要規則：
- 不要輸出推理過程。
- 不要使用 Markdown 粗體。
- 若資料不足，要明確說明是估計值。
- 回答需實用、保守，避免醫療診斷。
- 最多四段，每段簡短。

辨識到的食物：
{foods}

營養資料：
{_format_nutrition(db_nutrition)}

檢索內容：
{_format_retrieved_docs(retrieved_docs)}

使用者問題：
{query}

請依序回答：
1. 主要餐點判讀
2. 熱量與營養重點
3. 健康建議
4. 注意事項
""".strip()
