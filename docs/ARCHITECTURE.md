# Architecture

```mermaid
flowchart LR
  A["Image upload"] --> B["FastAPI /api/v1/detect"]
  B --> C["YOLOv8 detector"]
  C --> D["Detected food names"]
  D --> E["BGE embedding"]
  E --> F["FAISS retrieval"]
  D --> G["SQLite nutrition lookup"]
  F --> H["Prompt builder"]
  G --> H
  H --> I["Ollama LLM"]
  I --> J["Nutrition advice response"]
  J --> K["Inference log"]
```

## Main Components

- `backend/main.py`: FastAPI application setup, lifespan initialization, route registration, demo page.
- `backend/routers/detection.py`: upload validation, YOLO call, RAG call, response shaping, inference logging.
- `backend/services/detector.py`: YOLOv8 wrapper with model hash tracking.
- `dataset/langgraph_rag.py`: LangGraph pipeline for embedding, FAISS search, SQLite lookup, prompt building, and LLM generation.
- `dataset/ollama_client.py`: Ollama chat client and fallback behavior.
- `dataset/prompt_templates.py`: public prompt template used by the nutrition assistant.
- `backend/db.py`: SQLite engine and inference log schema.

## Runtime Flow

1. FastAPI starts and creates database tables.
2. The app loads YOLO weights from `YOLO_MODEL_PATH` or `runs/**/weights/best.pt`.
3. The app builds the RAG graph.
4. `/api/v1/detect` receives an image.
5. YOLO returns detected foods.
6. RAG retrieves nutrition context and sends a prompt to Ollama.
7. The API returns detections, advice, latency, token usage, warnings, and degradation status.
