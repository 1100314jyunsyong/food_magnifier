import requests
import time
from pathlib import Path
from project_paths import project_path

API_URL = "http://localhost:8000/api/v1/detect"
FIXTURE_DIR = project_path("tests", "fixtures")

def test_one_image(filename):
    img = FIXTURE_DIR / filename
    print("=" * 80)
    print(f"測試圖片：{img}")
    print(f"存在：{img.exists()}")

    if not img.exists():
        return

    t0 = time.time()

    with open(img, "rb") as f:
        try:
            r = requests.post(
                API_URL,
                files={"file": (filename, f, "image/jpeg")},
                data={"user_query": "這份餐點營養如何？請簡短回答。"},
                timeout=180,
            )
        except Exception as e:
            print(f"❌ Request exception: {e}")
            return

    elapsed = time.time() - t0

    print(f"HTTP status: {r.status_code}")
    print(f"Elapsed: {elapsed:.2f} 秒")
    print("Response:")
    print(r.text[:2000])

if __name__ == "__main__":
    test_one_image("pizza_test.jpg")
    test_one_image("empty_table.jpg")
