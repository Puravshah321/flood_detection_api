from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import io
import tensorflow as tf
import os

# ======================
# LOAD MODEL
# ======================
MODEL_PATH = "app/model/CNN.keras"
photo_model = tf.keras.models.load_model(MODEL_PATH)

# ======================
# FASTAPI APP
# ======================
app = FastAPI(title="Hybrid Flood Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================================================
# SATELLITE-BASED FLOOD ANALYSIS
# ==================================================
@app.post("/analyze/satellite")
async def analyze_satellite(file: UploadFile = File(...)):
    try:
        data = np.load(io.BytesIO(await file.read()))
        array = data[list(data.keys())[0]].astype(float)

        # Normalize
        array = np.nan_to_num(array)
        array = (array - array.min()) / (array.max() - array.min() + 1e-6)

        mean = np.mean(array)
        std = np.std(array)
        threshold = min(mean + 0.8 * std, 0.9)

        flooded_pixels = np.sum(array >= threshold)
        total_pixels = array.size
        flood_ratio = flooded_pixels / total_pixels

        if flood_ratio >= 0.45:
            risk = "Severe Flood Risk"
        elif flood_ratio >= 0.30:
            risk = "High Flood Risk"
        elif flood_ratio >= 0.15:
            risk = "Moderate Flood Risk"
        else:
            risk = "Low Flood Risk"

        explanation = (
            f"Flood risk was estimated using adaptive intensity thresholding. "
            f"{round(flood_ratio * 100, 2)}% of the region indicates {risk.lower()}."
        )

        return {
            "mode": "satellite-based",
            "analysis": risk,
            "flood_pixel_ratio": round(float(flood_ratio), 4),
            "threshold_used": round(float(threshold), 4),
            "mean_intensity": round(float(mean), 4),
            "std_intensity": round(float(std), 4),
            "explanation": explanation
        }

    except Exception as e:
        return {
            "error": "Failed to analyze satellite data",
            "details": str(e)
        }
