import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.utils import to_categorical
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parent

# -------------------------
# Load data
# -------------------------
X = np.load(BASE_DIR / "data" / "X_audio.npy")   # shape: (N, 173, 13)
y_raw = np.load(BASE_DIR / "data" / "y_audio.npy")     # shape: (N,)

print("X shape:", X.shape)
print("y shape:", y_raw.shape)
print("Unique labels:", np.unique(y_raw))

# One-hot labels for training
y_cat = to_categorical(y_raw, num_classes=7)

# -------------------------
# Train/val split (STRATIFIED)
# -------------------------
X_train, X_val, y_train, y_val, y_train_raw, y_val_raw = train_test_split(
    X, y_cat, y_raw,
    test_size=0.2,
    random_state=42,
    stratify=y_raw
)

# -------------------------
# NORMALIZE (RIGHT HERE)
# -------------------------
# Use ONLY training stats (prevents data leakage)
X_mean = X_train.mean(axis=(0, 1), keepdims=True)
X_std  = X_train.std(axis=(0, 1), keepdims=True) + 1e-6

X_train = (X_train - X_mean) / X_std
X_val   = (X_val   - X_mean) / X_std

# -------------------------
# Build GRU model (audio)
# -------------------------
model = models.Sequential([
    layers.Input(shape=(173, 13)),
    layers.GRU(64, return_sequences=True),
    layers.Dropout(0.2),
    layers.GRU(64),
    layers.Dropout(0.2),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(7, activation='softmax')
])

# IMPORTANT: compile after model is created
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# -------------------------
# Callbacks (stop early + reduce learning rate)
# -------------------------
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-5
)

# -------------------------
# Train
# -------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40,          # maximum; early stopping will stop earlier
    batch_size=16,      # smaller batch helps small datasets
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# -------------------------
# Evaluate
# -------------------------
loss, acc = model.evaluate(X_val, y_val, verbose=0)
print("\nValidation Accuracy:", acc)

# Predictions for confusion matrix / report
y_pred = np.argmax(model.predict(X_val), axis=1)
y_true = y_val_raw  # already integer labels

print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# -------------------------
# Save
# -------------------------
model.save(BASE_DIR / "gru_emotion_model.keras")
print("\nGRU model trained and saved as gru_emotion_model.keras")