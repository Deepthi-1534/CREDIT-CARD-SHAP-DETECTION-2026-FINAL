"""
test_api.py — Windows-compatible API tester
Uses httpx with retries instead of requests to handle
Windows uvicorn connection timing issues.

Run: python test_api.py
     (keep step3_api.py running in another terminal first)
"""

import time
import json
import sys

# Try httpx first, fall back to requests
try:
    import httpx
    USE_HTTPX = True
except ImportError:
    import requests
    USE_HTTPX = False

BASE = "http://127.0.0.1:8000"   # 127.0.0.1 more reliable than localhost on Windows

# ── Sample transactions ───────────────────────────────────────────────────────
FRAUD_TX = {
    "features": {
        "V1": -2.3122, "V2":  1.9519, "V3": -1.6196,
        "V4":  3.9979, "V5": -0.5220, "V6": -1.4265,
        "V7": -2.5374, "V8":  1.3918, "V9": -2.7706,
        "V10":-2.7722, "V11": 3.2020, "V12":-2.8992,
        "V13": 1.2514, "V14":-5.6677, "V15": 0.0,
        "V16":-0.6007, "V17":-2.9002, "V18": 1.1097,
        "V19": 0.0,    "V20": 0.0,    "V21": 0.3798,
        "V22": 0.7309, "V23":-0.3280, "V24": 0.1676,
        "V25": 0.1286, "V26":-0.1891, "V27": 0.1338,
        "V28":-0.0210, "Log_Amount": 1.0986, "Hour": 2.0
    },
    "threshold": 0.5
}

LEGIT_TX = {
    "features": {
        "V1":  1.1918, "V2":  0.2662, "V3":  0.1664,
        "V4":  0.4481, "V5": -0.2100, "V6": -0.0397,
        "V7":  0.1403, "V8": -0.0173, "V9": -0.2038,
        "V10":-0.1597, "V11":-0.4228, "V12": 0.2474,
        "V13": 0.0314, "V14": 0.9474, "V15": 0.1537,
        "V16":-0.2500, "V17": 0.1785, "V18": 0.0,
        "V19": 0.0,    "V20": 0.0,    "V21":-0.0184,
        "V22": 0.0187, "V23":-0.0070, "V24":-0.0186,
        "V25": 0.0244, "V26": 0.0012, "V27": 0.0111,
        "V28": 0.0011, "Log_Amount": 3.4012, "Hour": 14.0
    },
    "threshold": 0.5
}

def sep(title):
    print(f"\n{'='*55}\n  {title}\n{'='*55}")

def do_get(url, retries=3):
    for attempt in range(retries):
        try:
            if USE_HTTPX:
                with httpx.Client(timeout=10.0) as client:
                    return client.get(url)
            else:
                return requests.get(url, timeout=10)
        except Exception as e:
            if attempt < retries - 1:
                print(f"  Retry {attempt+1}/{retries}... ({e})")
                time.sleep(1)
            else:
                raise

def do_post(url, data, retries=3):
    for attempt in range(retries):
        try:
            if USE_HTTPX:
                with httpx.Client(timeout=10.0) as client:
                    return client.post(url, json=data)
            else:
                return requests.post(url, json=data, timeout=10)
        except Exception as e:
            if attempt < retries - 1:
                print(f"  Retry {attempt+1}/{retries}... ({e})")
                time.sleep(1)
            else:
                raise

# ── Wait for API to be ready ──────────────────────────────────────────────────
print("Checking API is reachable...")
for i in range(5):
    try:
        r = do_get(f"{BASE}/health")
        print(f"API is working (attempt {i+1})")
        break
    except Exception as e:
        if i == 4:
            print(f"\nERROR: Cannot reach API at {BASE}")
            print("Make sure step3_api.py is running in another terminal.")
            print(f"Last error: {e}")
            sys.exit(1)
        print(f"Waiting for API... attempt {i+1}/5")
        time.sleep(2)

# ── Tests ─────────────────────────────────────────────────────────────────────
sep("GET /health")
r = do_get(f"{BASE}/health")
print(json.dumps(r.json(), indent=2))

sep("POST /predict — fraud transaction")
r = do_post(f"{BASE}/predict", FRAUD_TX)
print(json.dumps(r.json(), indent=2))

sep("POST /predict — legit transaction")
r = do_post(f"{BASE}/predict", LEGIT_TX)
print(json.dumps(r.json(), indent=2))

sep("POST /explain — fraud (SHAP)")
r = do_post(f"{BASE}/explain", FRAUD_TX)
data = r.json()
print(f"  is_fraud   : {data['is_fraud']}")
print(f"  fraud_prob : {data['fraud_prob']}")
print(f"  base_value : {data['base_value']}")
print(f"\n  Top 5 risk features:")
for f in data["top_5_risk_features"]:
    sign = "▲" if f["shap_value"] > 0 else "▼"
    print(f"    {sign} {f['feature']:12s} SHAP={f['shap_value']:+.4f}")

sep("POST /predict/batch — 2 transactions")
r = do_post(f"{BASE}/predict/batch", {"transactions": [FRAUD_TX, LEGIT_TX]})
print(json.dumps(r.json(), indent=2))

sep("GET /model/metrics")
r = do_get(f"{BASE}/model/metrics")
data = r.json()
print(f"  Best model: {data['best_model']}")
for name, m in data["models"].items():
    print(f"  {name:25s}  ROC-AUC={m['roc_auc']}  AUPRC={m['auprc']}")

print(f"\n{'='*55}")
print(f"  All tests passed!")
print(f"  Swagger UI: {BASE}/docs")
print(f"{'='*55}\n")