import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

BASE_DIR = Path(__file__).resolve().parent

# 1) Load audio features and labels (same as LSTM)
X = np.load(BASE_DIR / "data" / "X_audio.npy")   # shape (N, 173, 13)
y = np.load(BASE_DIR / "data" / "y_audio.npy")         # shape (N,)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Unique labels:", np.unique(y))

# 2) Flatten audio (LogReg needs 2D: (N, features))
X_flat = X.reshape(X.shape[0], -1)  # (N, 173*13)

# 3) Same split as your LSTM
X_train, X_val, y_train, y_val = train_test_split(
    X_flat, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Logistic Regression baseline
# - StandardScaler helps because features have different scales
# - class_weight="balanced" helps with class imbalance
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        n_jobs=1,
        class_weight="balanced"
    )
)

print("Training audio logistic regression baseline...")
model.fit(X_train, y_train)

# 5) Evaluate
y_pred = model.predict(X_val)

print("Accuracy:", accuracy_score(y_val, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_val, y_pred))

# 6) Save
joblib.dump(model, BASE_DIR / "logreg_audio_model.pkl")
print("Saved: logreg_audio_model.pkl")