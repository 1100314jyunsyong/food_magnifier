# tests/test_connection.py
import requests

def test_ollama_tags():
    r = requests.get('http://localhost:11434/api/tags', timeout=5)
    assert r.status_code == 200
    assert any('gpt-oss' in m['name'] for m in r.json()['models'])
    print('✅ Ollama tags OK')

def test_ollama_inference():
    r = requests.post('http://localhost:11434/api/chat', json={
        'model': 'gemma4:e4b',
        'messages': [{'role': 'user', 'content': '用繁體中文說你好'}],
        'stream': False
    }, timeout=60)
    assert r.status_code == 200 and len(r.json()['message']['content']) > 0
    print(f'✅ Ollama inference OK：{r.json()["message"]["content"][:50]}')

if __name__ == '__main__':
    try: test_ollama_tags(); 
    except Exception as e: print(f'❌ test_ollama_tags: {e}')
    try: test_ollama_inference()
    except Exception as e: print(f'❌ test_ollama_inference: {e}')