import json
import pickle
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Optional, TypedDict

import faiss
import numpy as np
import torch
from langgraph.graph import END, StateGraph
from sentence_transformers import SentenceTransformer

from dataset.ollama_client import ollama_chat_with_fallback
from dataset.prompt_templates import build_cot_prompt
from project_paths import NUTRITION_DB_PATH, VECTOR_INDEX_DIR


class RAGState(TypedDict):
    detected_foods: list[str]
    yolo_confs: list[float]
    user_query: str
    query_embedding: Optional[Any]
    retrieved_docs: list[dict]
    db_nutrition: list[dict]
    prompt: str
    llm_response: str
    request_id: str
    timings: dict
    tokens: dict
    degraded: bool
    error: Optional[str]


@dataclass
class RAGResources:
    embedder: SentenceTransformer
    faiss_idx: Any
    metadata: list[dict]
    texts: list[str]


_resources: RAGResources | None = None


def load_resources() -> RAGResources:
    global _resources
    if _resources is not None:
        return _resources

    meta_path = VECTOR_INDEX_DIR / "index_metadata.json"
    index_path = VECTOR_INDEX_DIR / "food_index.bin"
    metadata_path = VECTOR_INDEX_DIR / "metadata.pkl"
    texts_path = VECTOR_INDEX_DIR / "texts.pkl"

    missing = [p for p in [meta_path, index_path, metadata_path, texts_path] if not p.exists()]
    if missing:
        paths = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Vector index files are missing. Build them with dataset/build_vector_index.py "
            f"or set VECTOR_INDEX_DIR. Missing: {paths}"
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        index_meta = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(index_meta["bge_model"], device=device)
    faiss_idx = faiss.read_index(str(index_path))
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)
    with open(texts_path, "rb") as f:
        texts = pickle.load(f)

    _resources = RAGResources(embedder, faiss_idx, metadata, texts)
    return _resources


def embed_query(state: RAGState) -> RAGState:
    resources = load_resources()
    t0 = time.time()
    query = " ".join(state["detected_foods"]) + " " + state["user_query"]
    vec = resources.embedder.encode([query], normalize_embeddings=True)
    return {
        **state,
        "query_embedding": vec,
        "timings": {**state.get("timings", {}), "embed_ms": int((time.time() - t0) * 1000)},
    }


def faiss_search(state: RAGState) -> RAGState:
    resources = load_resources()
    t0 = time.time()
    scores, indexes = resources.faiss_idx.search(
        state["query_embedding"].astype(np.float32),
        k=5,
    )
    docs = [
        {
            "score": float(score),
            "text": resources.texts[index],
            "meta": resources.metadata[index],
        }
        for score, index in zip(scores[0], indexes[0])
        if index >= 0
    ]
    return {
        **state,
        "retrieved_docs": docs,
        "timings": {**state["timings"], "faiss_ms": int((time.time() - t0) * 1000)},
    }


def sql_lookup(state: RAGState) -> RAGState:
    t0 = time.time()
    nutrition = []
    conn = sqlite3.connect(str(NUTRITION_DB_PATH))
    try:
        columns = [
            col[0]
            for col in conn.execute("SELECT * FROM food_nutrition LIMIT 0").description
        ]
        for food_name in state["detected_foods"]:
            row = conn.execute(
                "SELECT * FROM food_nutrition WHERE food_name_en=?",
                (food_name,),
            ).fetchone()
            if row:
                nutrition.append(dict(zip(columns, row)))
    finally:
        conn.close()

    return {
        **state,
        "db_nutrition": nutrition,
        "timings": {**state["timings"], "sql_ms": int((time.time() - t0) * 1000)},
    }


def build_prompt(state: RAGState) -> RAGState:
    return {
        **state,
        "prompt": build_cot_prompt(
            state["detected_foods"],
            state["db_nutrition"],
            state["retrieved_docs"],
            state["user_query"],
        ),
    }


def llm_generate(state: RAGState) -> RAGState:
    t0 = time.time()
    result = ollama_chat_with_fallback(state["prompt"], state["detected_foods"])
    return {
        **state,
        "llm_response": result["content"],
        "tokens": {
            "prompt": result["prompt_tokens"],
            "completion": result["completion_tokens"],
            "model": result["model"],
        },
        "degraded": result["degraded"],
        "error": result["error"],
        "timings": {**state["timings"], "llm_ms": int((time.time() - t0) * 1000)},
    }


def log_result(state: RAGState) -> RAGState:
    return state


def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("embed_query", embed_query)
    graph.add_node("faiss_search", faiss_search)
    graph.add_node("sql_lookup", sql_lookup)
    graph.add_node("build_prompt", build_prompt)
    graph.add_node("llm_generate", llm_generate)
    graph.add_node("log_result", log_result)

    graph.set_entry_point("embed_query")
    graph.add_edge("embed_query", "faiss_search")
    graph.add_edge("faiss_search", "sql_lookup")
    graph.add_edge("sql_lookup", "build_prompt")
    graph.add_edge("build_prompt", "llm_generate")
    graph.add_edge("llm_generate", "log_result")
    graph.add_edge("log_result", END)
    return graph.compile()
