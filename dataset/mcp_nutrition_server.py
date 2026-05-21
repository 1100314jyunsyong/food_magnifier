import json
import pickle
import sqlite3
from typing import Any

import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from project_paths import NUTRITION_DB_PATH, VECTOR_INDEX_DIR


mcp_app = FastAPI(title="Nutrition Search Server", version="1.0.0")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class SearchResult(BaseModel):
    food_zh: str
    food_en: str
    score: float
    nutrition: dict[str, Any]
    knowledge: str


class SearchResources:
    def __init__(self):
        meta_path = VECTOR_INDEX_DIR / "index_metadata.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            index_meta = json.load(f)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(index_meta["bge_model"], device=device)
        self.faiss_idx = faiss.read_index(str(VECTOR_INDEX_DIR / "food_index.bin"))
        with open(VECTOR_INDEX_DIR / "metadata.pkl", "rb") as f:
            self.metadata = pickle.load(f)
        with open(VECTOR_INDEX_DIR / "texts.pkl", "rb") as f:
            self.texts = pickle.load(f)


resources: SearchResources | None = None


def get_resources() -> SearchResources:
    global resources
    if resources is None:
        resources = SearchResources()
    return resources


@mcp_app.post("/mcp/search", response_model=list[SearchResult])
async def mcp_search(req: SearchRequest):
    res = get_resources()
    vec = res.embedder.encode([req.query], normalize_embeddings=True)
    scores, indexes = res.faiss_idx.search(vec.astype(np.float32), req.top_k)

    conn = sqlite3.connect(str(NUTRITION_DB_PATH))
    results = []
    try:
        for score, index in zip(scores[0], indexes[0]):
            if index < 0:
                continue
            meta = res.metadata[index]
            row = conn.execute(
                "SELECT * FROM food_nutrition WHERE food_name_en=?",
                (meta["en"],),
            ).fetchone()
            if row:
                results.append(
                    SearchResult(
                        food_zh=meta["zh"],
                        food_en=meta["en"],
                        score=float(score),
                        nutrition={"calories": row[3], "protein": row[4], "fat": row[5]},
                        knowledge=res.texts[index],
                    )
                )
    finally:
        conn.close()

    return results


if __name__ == "__main__":
    uvicorn.run(mcp_app, host="0.0.0.0", port=8002)
