# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 12:47:39 2026

@author: svcs
"""

import numpy as np
import joblib
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from scipy.signal import butter, filtfilt, find_peaks
from fastapi.middleware.cors import CORSMiddleware

# =========================
# LOAD MODEL (RELATIVE PATH)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="PPG Heart Rate & BP API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later if needed
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# REQUEST SCHEMA
# =========================
class PPGRequest(BaseModel):
    ppg_signal: List[float]

# =========================
# SIGNAL PROCESSING
# =========================
def bandpass_filter(ppg, fs=100):
    nyq = 0.5 * fs
    b, a = butter(2, [0.5 / nyq, 8 / nyq], btype="band")
    return filtfilt(b, a, ppg)

def extract_features(ppg, fs=100):
    peaks, _ = find_peaks(ppg, distance=fs * 0.5)
    if len(peaks) < 2:
        return None, None

    rr = np.diff(peaks) / fs
    hr = 60 / np.mean(rr)

    features = [
        hr,
        np.std(rr),
        np.mean(ppg),
        np.std(ppg),
        np.max(ppg),
        np.min(ppg),
    ]

    return np.array(features), round(float(hr), 1)

# =========================
# API ENDPOINTS
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: PPGRequest):
    ppg = np.array(data.ppg_signal)

    if len(ppg) < 100:
        raise HTTPException(
            status_code=400,
            detail="PPG signal too short. Provide at least 1–2 seconds of data."
        )

    try:
        filtered = bandpass_filter(ppg)
        filtered = (filtered - np.mean(filtered)) / np.std(filtered)

        features, hr = extract_features(filtered)
        if features is None:
            raise ValueError("Peak detection failed")

        sbp, dbp = model.predict(features.reshape(1, -1))[0]

        return {
            "heart_rate": hr,
            "sbp": round(float(sbp), 1),
            "dbp": round(float(dbp), 1),
            "note": "Wellness only. Not a medical device."
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or low-quality PPG signal ({str(e)})"
        )

