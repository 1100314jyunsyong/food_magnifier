import glob
import json
import logging
import os
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.db import Base, engine
from backend.routers import detection, health, nutrition
from backend.services.detector import FoodDetector
from dataset.langgraph_rag import build_rag_graph
from dataset.ollama_client import check_ollama_connection
from project_paths import PROJECT_ROOT, VECTOR_INDEX_DIR, YOLO_MODEL_PATH


API_VERSION = "v4.1.0"
RUN_ID = str(uuid.uuid4())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

limiter = Limiter(key_func=get_remote_address, default_limits=["10/minute", "100/hour"])


def find_latest_yolo_weight() -> str:
    if YOLO_MODEL_PATH:
        configured = Path(YOLO_MODEL_PATH)
        if configured.exists():
            return str(configured)
        raise RuntimeError(f"YOLO_MODEL_PATH is set but not found: {configured}")

    search_patterns = [
        str(PROJECT_ROOT / "dataset" / "runs" / "**" / "weights" / "best.pt"),
        str(PROJECT_ROOT / "runs" / "**" / "weights" / "best.pt"),
    ]

    weights: list[str] = []
    for pattern in search_patterns:
        weights.extend(glob.glob(pattern, recursive=True))

    if weights:
        return sorted(weights, key=os.path.getmtime)[-1]

    fallback = PROJECT_ROOT / "runs" / "best.pt"
    if fallback.exists():
        return str(fallback)

    raise RuntimeError(
        "No YOLO weight found. Set YOLO_MODEL_PATH or place best.pt under "
        f"{PROJECT_ROOT / 'runs'}."
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Food Magnifier Plus API")
    logger.info("API_VERSION=%s RUN_ID=%s PROJECT_ROOT=%s", API_VERSION, RUN_ID, PROJECT_ROOT)

    app.state.run_id = RUN_ID
    app.state.api_version = API_VERSION
    app.state.startup_ok = False
    app.state.startup_error = None
    app.state.detector = None
    app.state.rag_graph = None
    app.state.bge_revision = "unknown"
    app.state.yolo_path = None

    try:
        Base.metadata.create_all(engine)

        try:
            info = check_ollama_connection()
            model_names = [m.get("name", "unknown") for m in info.get("models", [])]
            logger.info("Ollama connection OK. Models: %s", model_names)
        except Exception as e:
            logger.warning("Ollama is unavailable; fallback mode may be used: %s", e)

        yolo_path = find_latest_yolo_weight()
        app.state.yolo_path = yolo_path
        app.state.detector = FoodDetector(yolo_path)

        app.state.rag_graph = build_rag_graph()

        meta_path = VECTOR_INDEX_DIR / "index_metadata.json"
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            app.state.bge_revision = meta.get("bge_revision", "unknown")
        except Exception as e:
            logger.warning("Unable to read vector index metadata: %s", e)

        app.state.startup_ok = True
        logger.info("Startup complete")
    except Exception as e:
        app.state.startup_ok = False
        app.state.startup_error = str(e)
        logger.error("Startup failed: %s", e)
        logger.error(traceback.format_exc())
        raise

    yield
    logger.info("Shutting down Food Magnifier Plus API")


app = FastAPI(
    title="Food Magnifier Plus API",
    version=API_VERSION,
    description="YOLOv8 food detection with nutrition RAG and Ollama-based advice.",
    lifespan=lifespan,
)

app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"error_code": "RATE_LIMITED", "message": str(exc), "http_status": 429},
    )


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error_code": exc.detail.get("code") if isinstance(exc.detail, dict) else "HTTP_ERROR",
            "message": exc.detail.get("message") if isinstance(exc.detail, dict) else str(exc.detail),
            "http_status": exc.status_code,
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception")
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"error_code": "INTERNAL_SERVER_ERROR", "message": str(exc), "http_status": 500},
    )


app.include_router(detection.router, prefix="/api/v1")
app.include_router(nutrition.router, prefix="/api/v1")
app.include_router(health.router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "version": API_VERSION,
        "status": "running",
        "detector": "YOLOv8",
        "llm": "Ollama",
        "rate_limit": "10/min, 100/hour",
    }


@app.get("/debug/state")
async def debug_state(request: Request):
    detector = getattr(request.app.state, "detector", None)
    rag_graph = getattr(request.app.state, "rag_graph", None)
    return {
        "run_id": getattr(request.app.state, "run_id", None),
        "startup_ok": getattr(request.app.state, "startup_ok", None),
        "startup_error": getattr(request.app.state, "startup_error", None),
        "has_detector": detector is not None,
        "has_rag_graph": rag_graph is not None,
        "api_version": getattr(request.app.state, "api_version", None),
        "bge_revision": getattr(request.app.state, "bge_revision", None),
        "yolo_path": getattr(request.app.state, "yolo_path", None),
        "detector_class": detector.__class__.__name__ if detector else None,
        "detector_model_sha": getattr(detector, "model_sha", None) if detector else None,
    }


@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    return """
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
  <title>Food Magnifier Plus Demo</title>
  <style>
    body { font-family: "Microsoft JhengHei", Arial, sans-serif; background:#f5f7fb; margin:0; padding:40px; color:#222; }
    main { max-width: 880px; margin:auto; background:#fff; padding:32px; border-radius:12px; box-shadow:0 6px 24px rgba(0,0,0,.08); }
    h1 { margin-top:0; color:#1f3b57; }
    label { display:block; margin-top:18px; margin-bottom:8px; font-weight:700; }
    input, textarea, button { width:100%; box-sizing:border-box; font-size:15px; }
    input, textarea { padding:12px; border:1px solid #ccc; border-radius:8px; }
    textarea { min-height:80px; resize:vertical; }
    button { margin-top:20px; padding:14px; border:0; border-radius:8px; background:#2f80ed; color:white; font-weight:700; cursor:pointer; }
    button:disabled { background:#999; cursor:not-allowed; }
    img { margin-top:20px; max-width:100%; border-radius:10px; display:none; }
    pre { white-space:pre-wrap; background:#f0f7ff; padding:18px; border-radius:10px; display:none; line-height:1.6; }
  </style>
</head>
<body>
<main>
  <h1>Food Magnifier Plus</h1>
  <label>餐點圖片</label>
  <input id="fileInput" type="file" accept="image/jpeg,image/png,image/webp">
  <img id="preview">
  <label>問題</label>
  <textarea id="query">請分析這份餐點的營養重點。</textarea>
  <button id="submitBtn" onclick="submitImage()">開始分析</button>
  <pre id="result"></pre>
</main>
<script>
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const result = document.getElementById("result");
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  preview.src = URL.createObjectURL(file);
  preview.style.display = "block";
});
async function submitImage() {
  const file = fileInput.files[0];
  if (!file) { alert("請先選擇圖片"); return; }
  const btn = document.getElementById("submitBtn");
  btn.disabled = true;
  result.style.display = "block";
  result.textContent = "分析中...";
  const formData = new FormData();
  formData.append("file", file);
  try {
    const url = "/api/v1/detect?user_query=" + encodeURIComponent(document.getElementById("query").value);
    const response = await fetch(url, { method: "POST", body: formData });
    const data = await response.json();
    result.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    result.textContent = String(err);
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
