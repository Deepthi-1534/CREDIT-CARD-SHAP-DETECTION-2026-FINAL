"""
step3_api.py — Windows-stable version
Run: python step3_api.py
Docs: http://127.0.0.1:8000/docs
"""

import os, json, joblib, shap, numpy as np, pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Fraud Detection API")

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

if os.path.isdir("outputs") and any(os.scandir("outputs")):
    app.mount("/static", StaticFiles(directory="outputs"), name="static")

# ── Load at startup ───────────────────────────────────────────────────────────
print("Loading model...")
MODEL     = joblib.load("models/best_model.pkl")
EXPLAINER = shap.TreeExplainer(MODEL)

with open("data/feature_names.json") as f:
    FEATURE_NAMES = json.load(f)
with open("outputs/results.json") as f:
    RESULTS = json.load(f)

print(f"Model loaded — {len(FEATURE_NAMES)} features")

# ── Schemas ───────────────────────────────────────────────────────────────────
class Transaction(BaseModel):
    features : Dict[str, float] = Field(..., example={
        "V14": -5.1, "V17": -3.2, "Log_Amount": 4.6, "Hour": 2.0})
    threshold: Optional[float] = Field(0.5, ge=0.0, le=1.0)

class PredictResponse(BaseModel):
    is_fraud: bool; fraud_prob: float; risk_level: str; threshold_used: float

class FeatureContribution(BaseModel):
    feature: str; shap_value: float; direction: str

class ExplainResponse(BaseModel):
    is_fraud: bool; fraud_prob: float; base_value: float
    top_5_risk_features: List[FeatureContribution]
    all_shap_values: Dict[str, float]

class BatchTransaction(BaseModel):
    transactions: List[Transaction]

# ── Helpers ───────────────────────────────────────────────────────────────────
def risk_label(p):
    return "LOW" if p<.3 else "MEDIUM" if p<.6 else "HIGH" if p<.85 else "CRITICAL"

def build_row(fd):
    return pd.DataFrame([{f: fd.get(f,0.0) for f in FEATURE_NAMES}], columns=FEATURE_NAMES)

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def root():
    return FileResponse("dashboard.html") if os.path.exists("dashboard.html") \
           else {"message": "visit /docs"}

@app.get("/health")
def health():
    return {"status":"ok","model":RESULTS.get("best_model"),
            "auprc":RESULTS["models"].get(RESULTS["best_model"],{}).get("auprc"),
            "roc_auc":RESULTS["models"].get(RESULTS["best_model"],{}).get("roc_auc"),
            "n_features":len(FEATURE_NAMES)}

@app.post("/predict", response_model=PredictResponse)
def predict(tx: Transaction):
    try:
        X = build_row(tx.features)
        p = float(MODEL.predict_proba(X)[0][1])
        return PredictResponse(is_fraud=p>=tx.threshold, fraud_prob=round(p,6),
                               risk_level=risk_label(p), threshold_used=tx.threshold)
    except Exception as e:
        raise HTTPException(422, str(e))

@app.post("/predict/batch")
def predict_batch(batch: BatchTransaction):
    try:
        X_all = pd.concat([build_row(t.features) for t in batch.transactions], ignore_index=True)
        probs = MODEL.predict_proba(X_all)[:,1]
        return [{"index":i,"is_fraud":float(p)>=batch.transactions[i].threshold,
                 "fraud_prob":round(float(p),6),"risk_level":risk_label(float(p))}
                for i,p in enumerate(probs)]
    except Exception as e:
        raise HTTPException(422, str(e))

@app.post("/explain", response_model=ExplainResponse)
def explain(tx: Transaction):
    try:
        X  = build_row(tx.features)
        p  = float(MODEL.predict_proba(X)[0][1])
        raw = EXPLAINER.shap_values(X)
        sv  = raw[1][0] if isinstance(raw, list) else raw[0]
        sd  = {f:round(float(v),6) for f,v in zip(FEATURE_NAMES,sv)}
        top = [FeatureContribution(feature=k,shap_value=v,
               direction="increases_fraud_risk" if v>0 else "decreases_fraud_risk")
               for k,v in sorted(sd.items(),key=lambda x:x[1],reverse=True)[:5]]
        base = EXPLAINER.expected_value
        if isinstance(base,(list,np.ndarray)): base = base[1]
        return ExplainResponse(is_fraud=p>=tx.threshold, fraud_prob=round(p,6),
                               base_value=round(float(base),6),
                               top_5_risk_features=top, all_shap_values=sd)
    except Exception as e:
        raise HTTPException(422, str(e))

@app.get("/model/metrics")
def model_metrics(): return RESULTS

@app.get("/model/features")
def model_features():
    try:
        with open("outputs/shap_values.json") as f: sd = json.load(f)
    except FileNotFoundError: sd = []
    return {"features":FEATURE_NAMES,"shap_importance":sd}

@app.get("/shap/summary")
def shap_summary():
    p="outputs/shap_summary.png"
    if not os.path.exists(p): raise HTTPException(404,"Run step2 first")
    return FileResponse(p,media_type="image/png")

@app.get("/shap/beeswarm")
def shap_beeswarm():
    p="outputs/shap_beeswarm.png"
    if not os.path.exists(p): raise HTTPException(404,"Run step2 first")
    return FileResponse(p,media_type="image/png")

@app.get("/shap/waterfall")
def shap_waterfall():
    p="outputs/shap_waterfall.png"
    if not os.path.exists(p): raise HTTPException(404,"Run step2 first")
    return FileResponse(p,media_type="image/png")

# ── Windows-stable entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="127.0.0.1",   # 127.0.0.1 more stable than 0.0.0.0 on Windows
        port=8000,
        reload=False,
        workers=1,
        loop="asyncio",     # force asyncio loop (more stable on Windows)
        http="h11",         # use h11 HTTP implementation (more stable than httptools on Windows)
    )