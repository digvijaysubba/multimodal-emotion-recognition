import os
import librosa
import json
import numpy as np
from pathlib import Path

emotion_map = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}
label_map = {
    "angry": 0, "disgust": 1, "fear": 2,
    "happy": 3, "neutral": 4, "sad": 5, "surprise": 6
}

def extract_mfcc(file_path, max_len=173):
    y, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    if mfcc.shape[1] < max_len:
        pad = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc.T

def load_ravdess_audio(base_path=None):

    BASE_DIR = Path(__file__).resolve().parent.parent  # go up to project root

    if base_path is None:
        base_path = BASE_DIR / "datasets" / "ravdess"

    X_audio, y_audio = [], []

    for actor in os.listdir(base_path):
        actor_path = os.path.join(base_path, actor)
        if not os.path.isdir(actor_path):
            continue
        for file in os.listdir(actor_path):
            if not file.endswith('.wav'):
                continue
            emotion_code = file.split('-')[2]
            emotion = emotion_map.get(emotion_code)
            if emotion and emotion in label_map:
                filepath = os.path.join(actor_path, file)
                features = extract_mfcc(filepath)
                X_audio.append(features)
                y_audio.append(label_map[emotion])

    return np.array(X_audio), np.array(y_audio)

X_audio, y_audio = load_ravdess_audio()

#  print class distribution
unique, counts = np.unique(y_audio, return_counts=True)
print("Audio class counts:", dict(zip(unique, counts)))



BASE_DIR = Path(__file__).resolve().parent.parent
data_dir = BASE_DIR / "data"
data_dir.mkdir(exist_ok=True)

np.save(data_dir / "X_audio.npy", X_audio)
np.save(data_dir / "y_audio.npy", y_audio)

with open(data_dir / "label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)

print("Saved X_audio.npy and y_audio.npy")
