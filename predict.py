import numpy as np
from utils import extract_frames
from tensorflow.keras.models import load_model

model = load_model("models/deepfake_model.h5")

def predict_video(video_path):
    frames = extract_frames(video_path)

    preds = model.predict(frames)

    avg_pred = np.mean(preds)

    if avg_pred > 0.5:
        return "FAKE"
    else:
        return "REAL"