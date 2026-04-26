from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import os
import json

app = FastAPI()

# allow frontend to call backend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# main.py is inside: .../CS Seminar FInal Project/dashboard_backend/main.py
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))  # .../dashboard_backend
PROJECT_DIR = os.path.dirname(PROJECT_DIR)                # .../CS Seminar FInal Project (inner)

CNN_MODEL_PATH = os.path.join(PROJECT_DIR, "cnn_emotion_model.keras")

print("Loading CNN model from:", CNN_MODEL_PATH)
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)

@app.get("/")
def home():
    return {"message": "Emotion Recognition API is running"}

# Keep this endpoint (model metadata)
@app.get("/model-info")
def model_info():
    return {
        "cnn_model_path": CNN_MODEL_PATH,
        "cnn_input_shape": str(cnn_model.input_shape),
        "cnn_output_shape": str(cnn_model.output_shape),
    }

# This is the one your dashboard cards should use
@app.get("/metrics")
def get_metrics():
    file_path = os.path.join(os.path.dirname(__file__), "metrics.json")
    with open(file_path, "r") as f:
        return json.load(f)

@app.get("/confusion")
def get_confusion():
    file_path = os.path.join(os.path.dirname(__file__), "confusion.json")
    with open(file_path, "r") as f:
        return json.load(f)