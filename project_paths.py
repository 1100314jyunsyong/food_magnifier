from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()

PROJECT_ROOT = Path(
    os.getenv("FOOD_MAGNIFIER_ROOT", Path(__file__).resolve().parent)
).resolve()

NUTRITION_DB_PATH = Path(
    os.getenv("NUTRITION_DB_PATH", PROJECT_ROOT / "nutrition.db")
).resolve()

VECTOR_INDEX_DIR = Path(
    os.getenv("VECTOR_INDEX_DIR", PROJECT_ROOT / "vector_index")
).resolve()

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH")


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)
