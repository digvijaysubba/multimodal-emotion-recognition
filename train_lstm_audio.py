# train_lstm.py
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Import the model architecture from models/
from models.lstm_model import build_lstm_model

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# -------------------------
# Load audio features
# -------------------------
X = np.load(DATA_DIR / "X_audio.npy")        # (N, 173, 13)
y_raw = np.load(DATA_DIR / "y_audio.npy")    # (N,)

print("X shape:", X.shape)
print("y shape:", y_raw.shape)
print("Unique labels:", np.unique(y_raw))

# One-hot encoding
y_cat = to_categorical(y_raw, num_classes=7)

# -------------------------
# Stratified split
# -------------------------
X_train, X_val, y_train, y_val, y_train_raw, y_val_raw, idx_train, idx_val = train_test_split(
    X, y_cat, y_raw, np.arange(len(y_raw)),
    test_size=0.2,
    random_state=42,
    stratify=y_raw
)

# Save audio test indices
np.save(BASE_DIR / "data" / "audio_test_indices.npy", idx_val)

# -------------------------
# Normalization (fit on train only)
# -------------------------
X_mean = X_train.mean(axis=(0, 1), keepdims=True)
X_std  = X_train.std(axis=(0, 1), keepdims=True) + 1e-6

X_train = (X_train - X_mean) / X_std
X_val   = (X_val   - X_mean) / X_std

# -------------------------
# Build + compile model
# -------------------------
model = build_lstm_model(input_shape=(173, 13), num_classes=7)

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
    patience=6,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-5
)

# -------------------------
# Train
# -------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=16,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# -------------------------
# Evaluate
# -------------------------
loss, acc = model.evaluate(X_val, y_val, verbose=0)
print("\nValidation Accuracy:", acc)

y_pred = np.argmax(model.predict(X_val), axis=1)
y_true = y_val_raw

print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# -------------------------
# Save
# -------------------------
model.save(BASE_DIR / "lstm_emotion_model.keras")
print("\nLSTM model saved as lstm_emotion_model.keras")