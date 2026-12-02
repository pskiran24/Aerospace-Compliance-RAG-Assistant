import requests
for url in ("http://localhost:6333/healthz", "http://localhost:8000/health"):
    try:
        r = requests.get(url, timeout=5)
        print(url, r.status_code, r.text[:200])
    except requests.RequestException as exc:
        print(url, "ERROR", exc)
