import glob
from pathlib import Path

from project_paths import project_path


BASE_DIR = project_path("dataset", "split_dataset")
SPLITS = ["train", "val", "test"]


def main() -> None:
    fixed_total = 0
    for split in SPLITS:
        label_dir = BASE_DIR / split / "labels"
        if not label_dir.exists():
            print(f"Label directory not found: {label_dir}")
            continue

        fixed_count = 0
        for filepath in glob.glob(str(label_dir / "*.txt")):
            path = Path(filepath)
            if path.name.startswith("uec_"):
                continue

            lines = path.read_text(encoding="utf-8").splitlines()
            updated = []
            for line in lines:
                parts = line.strip().split()
                if parts and parts[0] == "0":
                    parts[0] = "256"
                updated.append(" ".join(parts))
            path.write_text("\n".join(updated) + "\n", encoding="utf-8")
            fixed_count += 1

        fixed_total += fixed_count
        print(f"{split}: fixed {fixed_count} label files")

    print(f"Done. Total fixed files: {fixed_total}")


if __name__ == "__main__":
    main()
