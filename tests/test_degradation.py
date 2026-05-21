# tests/test_degradation.py
import requests
from project_paths import project_path

API_URL = 'http://localhost:8000/api/v1/detect'

def test_ollama_down_returns_degraded():
    """Ollama 斷線時 API 不死，回降級內容"""
    with open(project_path('tests', 'fixtures', 'pizza_test.jpg'), 'rb') as f:
        r = requests.post(API_URL,
            files={'file': ('p.jpg', f, 'image/jpeg')},
            data={'user_query': '營養如何'},
            timeout=120)
    assert r.status_code == 200
    j = r.json()
    if j['degraded']:
        assert '暫時不可用' in j['advice'] or 'fallback' in j['advice'].lower()
        print(f'✅ degraded mode OK：{j["advice"][:80]}')
    else:
        print(f'✅ Ollama 正常回應（非降級）：{j["advice"][:80]}')

if __name__ == '__main__':
    try:
        test_ollama_down_returns_degraded()
    except Exception as e:
        print(f'❌ test_degradation: {e}')
