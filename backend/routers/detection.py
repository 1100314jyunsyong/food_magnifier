import io
import json
import time
import uuid

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from PIL import Image
from sqlalchemy.orm import Session

from backend.db import InferenceLog, get_db
from dataset.ollama_client import ollama_brief_reply


router = APIRouter(tags=["Detection"])


def is_food_related_query(query: str) -> bool:
    if not query or not query.strip():
        return True

    q = query.lower().strip()
    keywords = [
        "熱量",
        "卡路里",
        "營養",
        "蛋白質",
        "脂肪",
        "碳水",
        "鈉",
        "糖",
        "健康",
        "飲食",
        "餐",
        "食物",
        "吃",
        "calorie",
        "kcal",
        "nutrition",
        "protein",
        "fat",
        "carb",
        "carbs",
        "sodium",
        "sugar",
        "diet",
        "healthy",
        "meal",
        "food",
        "eat",
    ]
    return any(keyword in q for keyword in keywords)


def _write_inference_log(
    db: Session,
    request: Request,
    request_id: str,
    food_names: list[str],
    yolo_confs: list[float],
    detector,
    advice: str,
    yolo_ms: int,
    total_ms: int,
    tokens: dict,
    timings: dict | None = None,
    rag_context: str = "",
    prompt: str = "",
    degraded: bool = False,
    error_message: str | None = None,
) -> None:
    timings = timings or {}
    log = InferenceLog(
        request_id=request_id,
        detected_foods=json.dumps(food_names, ensure_ascii=False),
        yolo_confs=json.dumps(yolo_confs),
        rag_context=rag_context,
        llm_prompt=prompt,
        llm_response=advice,
        yolo_ms=yolo_ms,
        embed_ms=timings.get("embed_ms", 0),
        faiss_ms=timings.get("faiss_ms", 0),
        sql_ms=timings.get("sql_ms", 0),
        llm_ms=timings.get("llm_ms", 0),
        total_ms=total_ms,
        prompt_tokens=tokens.get("prompt", 0),
        completion_tokens=tokens.get("completion", 0),
        yolo_model_sha=getattr(detector, "model_sha", "unknown"),
        ollama_model=tokens.get("model", "unknown"),
        bge_revision=getattr(request.app.state, "bge_revision", "unknown"),
        api_version=getattr(request.app.state, "api_version", "unknown"),
        degraded=1 if degraded else 0,
        error_message=error_message,
    )
    db.add(log)
    db.commit()


@router.post("/detect")
async def detect_food(
    request: Request,
    file: UploadFile = File(...),
    user_query: str = "",
    db: Session = Depends(get_db),
):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            400,
            {"code": "INVALID_FILE_TYPE", "message": "Only JPG, PNG, and WebP are supported."},
        )

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, {"code": "FILE_TOO_LARGE", "message": "File exceeds 10 MB."})

    try:
        img_np = np.array(Image.open(io.BytesIO(content)).convert("RGB"))
    except Exception as e:
        raise HTTPException(400, {"code": "INVALID_IMAGE", "message": str(e)}) from e

    t0 = time.time()
    request_id = str(uuid.uuid4())
    detector = request.app.state.detector

    t1 = time.time()
    yolo_results = detector.detect_and_classify(img_np)
    yolo_ms = int((time.time() - t1) * 1000)

    if not yolo_results:
        raise HTTPException(
            422,
            {"code": "NO_FOOD_DETECTED", "message": "No food was detected in the image."},
        )

    food_names = [item["food_name"] for item in yolo_results]
    yolo_confs = [item["confidence"] for item in yolo_results]

    if user_query and not is_food_related_query(user_query):
        t_llm = time.time()
        prompt = (
            f"Detected foods: {', '.join(food_names)}\n"
            f"User question: {user_query}\n\n"
            "Reply briefly in Traditional Chinese. Mention that the question is not nutrition-related, "
            "but still acknowledge the detected food. Do not reveal reasoning."
        )

        try:
            brief = ollama_brief_reply(prompt, max_tokens=160, timeout=20)
            advice = brief["content"]
            tokens = {
                "prompt": brief.get("prompt_tokens", 0),
                "completion": brief.get("completion_tokens", 0),
                "model": brief.get("model", "unknown"),
            }
            degraded = False
            error_message = None
        except Exception as e:
            advice = (
                f"我辨識到的食物包含：{'、'.join(food_names)}。"
                "目前語言模型暫時無法回應，請稍後再試。"
            )
            tokens = {"prompt": 0, "completion": 0, "model": "brief_fallback"}
            degraded = True
            error_message = str(e)[:300]

        llm_ms = int((time.time() - t_llm) * 1000)
        total_ms = int((time.time() - t0) * 1000)
        timings = {"embed_ms": 0, "faiss_ms": 0, "sql_ms": 0, "llm_ms": llm_ms}
        _write_inference_log(
            db,
            request,
            request_id,
            food_names,
            yolo_confs,
            detector,
            advice,
            yolo_ms,
            total_ms,
            tokens,
            timings=timings,
            prompt=prompt,
            degraded=degraded,
            error_message=error_message,
        )

        return {
            "request_id": request_id,
            "detections": yolo_results,
            "advice": advice,
            "degraded": degraded,
            "latency": {"total_ms": total_ms, "yolo_ms": yolo_ms, **timings},
            "tokens": tokens,
            "warnings": [f"Latency {total_ms}ms exceeds 30s SLA"] if total_ms > 30000 else [],
        }

    final_state = request.app.state.rag_graph.invoke(
        {
            "detected_foods": food_names,
            "yolo_confs": yolo_confs,
            "user_query": user_query,
            "query_embedding": None,
            "retrieved_docs": [],
            "db_nutrition": [],
            "prompt": "",
            "llm_response": "",
            "request_id": request_id,
            "timings": {},
            "tokens": {},
            "degraded": False,
            "error": None,
        }
    )

    total_ms = int((time.time() - t0) * 1000)
    timings = final_state["timings"]
    tokens = final_state["tokens"]
    rag_context = final_state["retrieved_docs"][0]["text"] if final_state["retrieved_docs"] else ""

    _write_inference_log(
        db,
        request,
        request_id,
        food_names,
        yolo_confs,
        detector,
        final_state["llm_response"],
        yolo_ms,
        total_ms,
        tokens,
        timings=timings,
        rag_context=rag_context,
        prompt=final_state["prompt"],
        degraded=final_state["degraded"],
        error_message=final_state.get("error"),
    )

    return {
        "request_id": request_id,
        "detections": yolo_results,
        "advice": final_state["llm_response"],
        "degraded": final_state["degraded"],
        "latency": {"total_ms": total_ms, "yolo_ms": yolo_ms, **timings},
        "tokens": tokens,
        "warnings": [f"Latency {total_ms}ms exceeds 30s SLA"] if total_ms > 30000 else [],
    }


@router.get("/inference_log")
async def get_inference_log(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(InferenceLog).order_by(InferenceLog.created_at.desc()).limit(limit).all()
    return [
        {
            "request_id": row.request_id,
            "foods": json.loads(row.detected_foods or "[]"),
            "response": row.llm_response,
            "latency": {
                "total": row.total_ms,
                "yolo": row.yolo_ms,
                "llm": row.llm_ms,
                "embed": row.embed_ms,
                "faiss": row.faiss_ms,
                "sql": row.sql_ms,
            },
            "tokens": {"prompt": row.prompt_tokens, "completion": row.completion_tokens},
            "degraded": bool(row.degraded),
            "time": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]
