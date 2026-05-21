import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app  # noqa: E402


def main() -> None:
    spec = app.openapi()
    output_path = PROJECT_ROOT / "docs" / "openapi.json"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
    print(f"OpenAPI {spec['info']['version']} exported to {output_path}")
    print(f"Endpoints: {len(spec['paths'])}")


if __name__ == "__main__":
    main()
