import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.utils import to_categorical
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

BASE_DIR = Path(__file__).resolve().parent

# -------------------------
# Load data
# -------------------------
X = np.load(BASE_DIR / "data" / "X_audio.npy")
y_raw = np.load(BASE_DIR / "data" / "y_audio.npy")

y_cat = to_categorical(y_raw, num_classes=7)

# -------------------------
# Split
# -------------------------
X_train, X_val, y_train, y_val, y_train_raw, y_val_raw = train_test_split(
    X, y_cat, y_raw,
    test_size=0.2,
    random_state=42,
    stratify=y_raw
)

# -------------------------
# ✅ NORMALIZE (ADD THIS)
# -------------------------
X_mean = X_train.mean(axis=(0, 1), keepdims=True)
X_std  = X_train.std(axis=(0, 1), keepdims=True) + 1e-6

X_train = (X_train - X_mean) / X_std
X_val   = (X_val   - X_mean) / X_std

# -------------------------
# Build 1D CNN
# -------------------------
model = models.Sequential([
    layers.Conv1D(64, kernel_size=3, activation='relu', input_shape=(173, 13)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=2),

    layers.Conv1D(128, kernel_size=3, activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(7, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=16,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

loss, acc = model.evaluate(X_val, y_val, verbose=0)
print("\nValidation Accuracy:", acc)

y_pred = np.argmax(model.predict(X_val), axis=1)
print("\nConfusion Matrix:\n", confusion_matrix(y_val_raw, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_val_raw, y_pred))

model.save(BASE_DIR / "cnn1d_emotion_model.keras")
print("\n1D CNN model saved.")