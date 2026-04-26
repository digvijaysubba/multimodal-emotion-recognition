# train_cnn.py
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

#  Import the model architecture from models/
from models.cnn_model import build_cnn_model

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# -------------------------
# Load image data and labels
# -------------------------
X = np.load(DATA_DIR / "X_img.npy")      # (N, 48, 48, 1)
y_raw = np.load(DATA_DIR / "y_img.npy")  # (N,)

print("X shape:", X.shape)
print("y shape:", y_raw.shape)
print("Unique labels:", np.unique(y_raw))

# One-hot encode labels (7 classes)
y = to_categorical(y_raw, num_classes=7)

# -------------------------
# Stratified split (recommended)
# -------------------------
# Create split ONCE
X_train, X_val, y_train, y_val, y_train_raw, y_val_raw, idx_train, idx_val = train_test_split(
    X, y, y_raw, np.arange(len(y_raw)),
    test_size=0.2,
    random_state=42,
    stratify=y_raw
)

# Save test indices
np.save(BASE_DIR / "data" / "image_test_indices.npy", idx_val)
# -------------------------
# Build + compile model
# -------------------------
model = build_cnn_model(input_shape=(48, 48, 1), num_classes=7)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# Callbacks
# -------------------------
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True
)

# -------------------------
# Train
# -------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# -------------------------
# Evaluate
# -------------------------
loss, acc = model.evaluate(X_val, y_val, verbose=0)
print("\nValidation Accuracy:", acc)

# Predictions
y_pred = np.argmax(model.predict(X_val), axis=1)
y_true = y_val_raw

print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# -------------------------
# Save
# -------------------------
model.save(BASE_DIR / "cnn_emotion_model.keras")
print("\nCNN model trained and saved as cnn_emotion_model.keras")