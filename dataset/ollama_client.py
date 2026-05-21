import os
import re
import time
from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b")
DEFAULT_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "30"))
DEFAULT_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "1024"))


class OllamaError(Exception):
    pass


def clean_advice_text(text: str) -> str:
    if not text:
        return ""

    text = text.strip()
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL | re.IGNORECASE)

    final_markers = [
        "Final Answer:",
        "final answer:",
        "content:",
        "Content:",
        "最終回答：",
        "回答：",
    ]
    for marker in final_markers:
        if marker in text:
            text = text.split(marker, 1)[1].strip()
            break

    text = text.replace("<thinking>", "").replace("</thinking>", "").replace("**", "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()


def check_ollama_connection() -> dict[str, Any]:
    resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    resp.raise_for_status()
    return resp.json()


@retry(
    stop=stop_after_attempt(1),
    wait=wait_fixed(1),
    retry=retry_if_exception_type(
        (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
    ),
)
def ollama_chat(
    prompt: str,
    model: str = OLLAMA_MODEL,
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    t0 = time.time()
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是食物營養分析助理。請用繁體中文回答，"
                    "只輸出給使用者看的結論，不要輸出推理過程、thinking 標籤或 Markdown 粗體。"
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 2048,
        },
    }

    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
        resp.raise_for_status()
    except requests.exceptions.Timeout as e:
        raise OllamaError(f"Ollama timeout after {timeout}s") from e
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(f"Ollama connection error: {e}") from e
    except requests.exceptions.HTTPError as e:
        status = getattr(e.response, "status_code", "unknown")
        text = getattr(e.response, "text", "")[:300]
        raise OllamaError(f"Ollama HTTP error {status}: {text}") from e

    data = resp.json()
    elapsed_ms = int((time.time() - t0) * 1000)
    message = data.get("message", {})
    content = clean_advice_text(message.get("content", ""))

    if not content:
        raise OllamaError("Ollama returned empty content")

    blocked_words = ["thinking", "<thinking>", "</thinking>", "推理過程"]
    lower_content = content.lower()
    if any(word.lower() in lower_content for word in blocked_words):
        raise OllamaError(f"Ollama leaked reasoning into content: {content[:200]}")

    return {
        "content": content,
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "completion_tokens": data.get("eval_count", 0),
        "model": data.get("model", model),
        "elapsed_ms": elapsed_ms,
    }


def ollama_brief_reply(
    prompt: str,
    model: str = OLLAMA_MODEL,
    temperature: float = 0.4,
    max_tokens: int = 256,
    timeout: int = 20,
) -> dict[str, Any]:
    return ollama_chat(
        f"/no_think\n{prompt}",
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )


def ollama_chat_with_fallback(prompt: str, foods: list[str]) -> dict[str, Any]:
    try:
        return {**ollama_chat(prompt), "degraded": False, "error": None}
    except Exception as e:
        food_text = "、".join(foods) if foods else "食物"
        fallback = (
            f"我辨識到的食物包含：{food_text}。\n"
            "目前語言模型服務暫時無法回應，因此先提供保守建議：留意份量、油脂與鈉含量，"
            "如果是正餐可搭配蔬菜與無糖飲品；若有過敏、疾病或特殊飲食需求，請以專業醫療建議為準。"
        )
        return {
            "content": fallback,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "model": "fallback",
            "elapsed_ms": 0,
            "degraded": True,
            "error": str(e)[:300],
        }
