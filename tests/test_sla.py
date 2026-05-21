# tests/test_sla.py
import requests, time, statistics
from project_paths import project_path

API_URL = 'http://localhost:8000/api/v1/detect'
SAMPLE  = project_path('tests', 'fixtures', 'pizza_test.jpg')
RUNS    = 10

def test_e2e_latency_sla():
    latencies = []
    print(f'🔄 執行 {RUNS} 次端到端測試...')
    for i in range(RUNS):
        with open(SAMPLE, 'rb') as f:
            t0 = time.time()
            r = requests.post(API_URL,
                files={'file': ('p.jpg', f, 'image/jpeg')},
                data={'user_query': '營養如何'},
                timeout=120)
            assert r.status_code == 200
            elapsed = int((time.time() - t0) * 1000)
            latencies.append(elapsed)
            print(f'   [{i+1}/{RUNS}] {elapsed}ms')

    avg = statistics.mean(latencies)
    p95 = statistics.quantiles(latencies, n=20)[18]
    print(f'\n📊 結果：平均 {avg:.0f}ms  |  P95 {p95:.0f}ms  |  SLA 目標 <30000ms')
    assert p95 < 30000, f'❌ P95 {p95}ms 超過 30s SLA'
    print('✅ SLA 通過！')

if __name__ == '__main__':
    try:
        test_e2e_latency_sla()
    except Exception as e:
        print(f'❌ test_sla: {e}')
