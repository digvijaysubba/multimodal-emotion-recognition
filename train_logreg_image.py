import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# Always load files relative to THIS script (fixes FileNotFound forever)
BASE_DIR = Path(__file__).resolve().parent

X = np.load(BASE_DIR / "data" / "X_img.npy")
y = np.load(BASE_DIR / "data" / "y_img.npy")  # integer labels 0-6 (NO one-hot)

print("Unique labels:", np.unique(y))
# OPTIONAL: start small so it finishes fast (you can increase later)
#X = X[:8000]
# y = y[:8000]

# Same split style as your CNN (same numbers)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Flatten images (48x48x1 -> 2304)
X_train = X_train.reshape(X_train.shape[0], -1)
X_val = X_val.reshape(X_val.shape[0], -1)

#  Fast logistic-regression-style baseline
model = make_pipeline(
    StandardScaler(with_mean=False),
    SGDClassifier(
        loss="log_loss",
        max_iter=1000,
        tol=1e-3,
        class_weight="balanced"
    )
)

print("Training baseline... (do NOT press Ctrl+C)")
model.fit(X_train, y_train)

y_pred = model.predict(X_val)
print("Accuracy:", accuracy_score(y_val, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))
print(classification_report(y_val, y_pred))

joblib.dump(model, BASE_DIR / "logreg_image_model.pkl")
print("Saved: logreg_image_model.pkl")