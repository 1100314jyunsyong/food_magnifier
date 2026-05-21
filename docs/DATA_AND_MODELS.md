# Data And Models

This repository keeps code and lightweight templates only. Large or generated assets should be stored outside Git.

## Expected Local Files

```text
models/best.pt
nutrition.db
vector_index/
  food_index.bin
  index_metadata.json
  metadata.pkl
  texts.pkl
dataset/split_dataset/
  train/
  val/
  test/
```

You can change these paths in `.env`:

```env
YOLO_MODEL_PATH=./models/best.pt
NUTRITION_DB_PATH=./nutrition.db
VECTOR_INDEX_DIR=./vector_index
```

## Rebuild Nutrition DB

Start from `data/nutrition_template.csv`, fill nutrition values, then run:

```bash
python dataset/import_nutrition_excel_to_db.py
```

Use `NUTRITION_INPUT_PATH` if your filled CSV lives elsewhere:

```bash
set NUTRITION_INPUT_PATH=C:\path\to\nutrition_filled.csv
python dataset/import_nutrition_excel_to_db.py
```

## Rebuild Vector Index

After `nutrition.db` exists:

```bash
python dataset/build_vector_index.py
```

## Prepare YOLO Dataset

The original dataset is not included. Place raw data locally, then use the scripts in `dataset/`:

```bash
python dataset/uec_to_yolo.py
python dataset/split_dataset.py
python dataset/verify_no_leakage.py
python dataset/verify_class_balance.py
```

## Train And Evaluate

Training config:

```bash
yolo detect train cfg=dataset/food_train_config.yaml
```

Evaluate:

```bash
python dataset/evaluate_model.py
python dataset/confusion_and_errors.py
```
