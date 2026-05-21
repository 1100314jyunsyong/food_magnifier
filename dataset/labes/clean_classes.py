from pathlib import Path


CLASSES_PATH = Path(__file__).resolve().parent / "classes.txt"


def main() -> None:
    lines = CLASSES_PATH.read_text(encoding="utf-8").splitlines()
    cleaned = []
    for line in lines:
        if "id" in line.lower() or not line.strip():
            continue
        parts = line.split()
        cleaned.append(" ".join(parts[1:]) if len(parts) >= 2 else line.strip())

    CLASSES_PATH.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    print(f"Cleaned classes file: {CLASSES_PATH}")


if __name__ == "__main__":
    main()
