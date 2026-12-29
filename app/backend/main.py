"""
Kiosk Guard backend.

Loads one or two exported ONNX PAD models and exposes /verify, which takes a
base64 face crop and returns live/spoof + confidence for each model, so the demo
can show the baseline and the hardened model side by side on the same image.

Put your exported files next to this file:
    model_hardened.onnx   (required)
    model_baseline.onnx   (optional, enables the side-by-side comparison)
    thresholds.json       (optional, validation-chosen P(live) cut-off per model; 0.5 if missing)

Run:
    cd app/backend
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).parent
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL_FILES = {
    "hardened": ["model_hardened.onnx", "model.onnx"],
    "baseline": ["model_baseline.onnx"],
}
sessions = {}
for name, candidates in MODEL_FILES.items():
    for fname in candidates:
        if (HERE / fname).exists():
            sessions[name] = ort.InferenceSession(str(HERE / fname), providers=["CPUExecutionProvider"])
            break
if not sessions:
    raise RuntimeError("No ONNX model found. Put model_hardened.onnx (and model_baseline.onnx) in app/backend/")

THRESHOLDS = {"baseline": 0.5, "hardened": 0.5}
if (HERE / "thresholds.json").exists():
    THRESHOLDS.update(json.loads((HERE / "thresholds.json").read_text()))

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VerifyRequest(BaseModel):
    image_b64: str  # base64 JPEG/PNG of an already-cropped face (data URL prefix is fine)


def preprocess(image_b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(image_b64.split(",")[-1])
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224))
    except (ValueError, UnidentifiedImageError, OSError) as e:
        raise HTTPException(status_code=400, detail="Could not read that image. Use a PNG or JPEG.") from e
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)


def score(session, x, threshold):
    logit = float(session.run(["logit"], {"input": x})[0].reshape(-1)[0])
    prob_live = 1.0 / (1.0 + np.exp(-logit))
    is_live = bool(prob_live >= threshold)  # same rule as evaluation/threshold_analysis.py
    return {
        "is_live": is_live,
        "confidence": float(prob_live if is_live else 1 - prob_live),
        "prob_live": float(prob_live),
        "threshold": float(threshold),
    }


@app.post("/verify")
def verify(req: VerifyRequest):
    x = preprocess(req.image_b64)
    results = {name: score(sess, x, THRESHOLDS[name]) for name, sess in sessions.items()}
    primary = results.get("hardened") or next(iter(results.values()))
    return {**primary, "models": results}


@app.get("/health")
def health():
    return {"status": "ok", "models": list(sessions), "thresholds": {n: THRESHOLDS[n] for n in sessions}}
