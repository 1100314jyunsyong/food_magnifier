# Food Magnifier Plus

Food Magnifier Plus 是一個以「食物辨識 + 營養檢索 + LLM 建議」為核心的 FastAPI 專案。使用者上傳餐點圖片後，系統會透過 YOLOv8 偵測食物，再結合 SQLite 營養資料、FAISS/BGE 向量檢索與 Ollama 產生繁體中文飲食建議。

## Highlights

- YOLOv8 food detection with confidence score and bounding box output
- SQLite nutrition lookup and inference logging
- FAISS vector index with BGE embeddings for nutrition knowledge retrieval
- LangGraph RAG pipeline
- Ollama integration with fallback response when LLM service is unavailable
- FastAPI docs, health check, demo page, and API tests

## Repository Layout

```text
backend/                  FastAPI app, routers, database model, YOLO detector
dataset/                  Dataset conversion, nutrition DB, FAISS/RAG, evaluation tools
dataset/labes/classes.txt Food class list used by the detector
tests/                    API and integration tests with small fixture images
data/                     Small public templates only
models/                   Placeholder for downloaded model weights
docs/                     OpenAPI export and project notes
project_paths.py          Portable path and environment-variable config
start.bat                 Windows local start helper
```

## External Assets

Large files are intentionally not committed to GitHub:

- YOLO weights such as `best.pt`
- raw datasets and split datasets
- `nutrition.db`
- FAISS index files under `vector_index/`
- experiment outputs under `runs/`

See [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md) for the expected local paths and rebuild commands.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training or inference, install the PyTorch build that matches your CUDA version.

## Configuration

Copy `.env.example` to `.env` and adjust local paths:

```env
FOOD_MAGNIFIER_ROOT=.
NUTRITION_DB_PATH=./nutrition.db
VECTOR_INDEX_DIR=./vector_index
YOLO_MODEL_PATH=./models/best.pt

OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:e4b
OLLAMA_TIMEOUT=30
OLLAMA_MAX_TOKENS=1024
```

No private server address is stored in this repository. Use `.env` locally for private infrastructure.

## Run

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Windows:

```bat
start.bat
```

Useful pages:

- API root: `http://localhost:8000/`
- Swagger docs: `http://localhost:8000/docs`
- Demo page: `http://localhost:8000/demo`

## Tests

The full API tests require the API server, YOLO weights, nutrition DB, vector index, and optionally Ollama.

```bash
pytest tests
```

Syntax-only check:

```bash
python -m compileall -q backend dataset tests project_paths.py export_openapi.py
```

## Project Status

This repository is prepared for portfolio and GitHub presentation. Model weights and datasets are excluded to keep the repository lightweight and to avoid exposing private machine information.
