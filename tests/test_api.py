# tests/test_api.py
import requests
from project_paths import project_path

BASE = 'http://localhost:8000'



def test_root_metadata():
    r = requests.get("http://localhost:8000/", timeout=10)
    assert r.status_code == 200
    j = r.json()

    assert j["version"] == "v4.1.0"
    assert j["status"] == "running"
    assert "YOLO" in j["detector"]
    assert "gemma4:e4b" in j["llm"]

    print(f"✅ root metadata OK：{j}")

def test_health_check():
    r = requests.get(f'{BASE}/api/v1/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'healthy'
    print('✅ health check OK')

def test_nutrition_status():
    r = requests.get(f'{BASE}/api/v1/nutrition/status')
    assert r.status_code == 200
    print('✅ nutrition status OK')

def test_detect_with_latency():
    with open(project_path('tests', 'fixtures', 'pizza_test.jpg'), 'rb') as f:
        r = requests.post(f'{BASE}/api/v1/detect',
            files={'file': ('p.jpg', f, 'image/jpeg')},
            data={'user_query': '熱量高嗎'},
            timeout=120)
    assert r.status_code == 200
    j = r.json()
    assert 'detections' in j and 'advice' in j and 'latency' in j
    assert all(k in j['latency'] for k in ['total_ms', 'yolo_ms'])
    assert 'tokens' in j
    print(f'✅ detect OK | 延遲:{j["latency"]["total_ms"]}ms | degraded:{j["degraded"]}')
    print(f'   偵測到：{[d["food_name"] for d in j["detections"]]}')

def test_no_food_returns_422():
    with open(project_path('tests', 'fixtures', 'empty_table.jpg'), 'rb') as f:
        r = requests.post(f'{BASE}/api/v1/detect',
            files={'file': ('e.jpg', f, 'image/jpeg')},
            timeout=30)
    assert r.status_code == 422
    assert r.json()['error_code'] == 'NO_FOOD_DETECTED'
    print('✅ no food → 422 OK')

def test_too_large_returns_413():
    r = requests.post(f'{BASE}/api/v1/detect',
        files={'file': ('b.jpg', b'0' * (11 * 1024 * 1024), 'image/jpeg')},
        timeout=30)
    assert r.status_code == 413
    assert r.json()['error_code'] == 'FILE_TOO_LARGE'
    print('✅ too large → 413 OK')

def test_inference_log_has_full_metadata():
    r = requests.get(f'{BASE}/api/v1/inference_log?limit=1', timeout=10)
    assert r.status_code == 200
    if r.json():
        log = r.json()[0]
        assert 'latency' in log and 'tokens' in log
        assert 'degraded' in log
        print(f'✅ inference_log OK：{log}')
    else:
        print('⚠️  inference_log 目前為空（先跑 test_detect_with_latency）')

if __name__ == '__main__':
    tests = [
        test_root_metadata,
        test_health_check,
        test_nutrition_status,
        test_detect_with_latency,
        test_no_food_returns_422,
        test_too_large_returns_413,
        test_inference_log_has_full_metadata,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f'❌ {t.__name__}: {e}')
            failed += 1
    print(f'\n結果：{passed} 通過 / {failed} 失敗')
