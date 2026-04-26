import os
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler

# Keras / TensorFlow models
from tensorflow.keras.models import load_model


# =========================
# Helpers
# =========================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def pretty_confusion_matrix(y_true, y_pred, title, out_path, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    print("\nConfusion Matrix:")
    print(cm)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def print_summary_row(model_name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    print(f"{model_name:<22}  Accuracy: {acc:.4f}   Macro F1: {macro:.4f}")
    return acc, macro


def table_print(title, rows):
    """
    rows: list of (model_name, acc, macro_f1)
    """
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"{'Model':<24} {'Accuracy':>10} {'Macro F1':>10}")
    print("-" * 70)
    for name, acc, macro in rows:
        print(f"{name:<24} {acc:>10.4f} {macro:>10.4f}")
    print("=" * 70 + "\n")


def normalize_audio_for_deep_models(X_train, X_test):
    """
    Works for:
      - 2D: (n_samples, n_features)
      - 3D: (n_samples, timesteps, n_features)
    Standardizes features using training set stats only.
    """
    scaler = StandardScaler()

    if X_train.ndim == 2:
        X_train_n = scaler.fit_transform(X_train)
        X_test_n = scaler.transform(X_test)
        return X_train_n, X_test_n

    if X_train.ndim == 3:
        n_train, t, f = X_train.shape
        n_test = X_test.shape[0]

        X_train_2d = X_train.reshape(n_train * t, f)
        X_test_2d = X_test.reshape(n_test * t, f)

        X_train_2d = scaler.fit_transform(X_train_2d)
        X_test_2d = scaler.transform(X_test_2d)

        X_train_n = X_train_2d.reshape(n_train, t, f)
        X_test_n = X_test_2d.reshape(n_test, t, f)
        return X_train_n, X_test_n

    raise ValueError(f"Unexpected audio shape: {X_train.shape}")


def predict_keras_class(model, X):
    """
    Handles:
      - softmax output: (n, num_classes)
      - sigmoid/1-unit output: (n, 1)  (binary)
    """
    probs = model.predict(X, verbose=0)
    if probs.ndim == 2 and probs.shape[1] > 1:
        return np.argmax(probs, axis=1)
    # binary fallback
    return (probs.reshape(-1) >= 0.5).astype(int)


# =========================
# Main Evaluation
# =========================

def evaluate_image_models(project_dir, results_dir):
    print("\n\n#############################")
    print("IMAGE MODELS EVALUATION")
    print("#############################")

    # Data
    X_img = np.load(os.path.join(project_dir, "data", "X_img.npy"))
    y_img = np.load(os.path.join(project_dir, "data", "y_img.npy"))

    # Split
    # Load saved test indices
    idx_test = np.load(os.path.join(project_dir, "data", "image_test_indices.npy"))

    X_test = X_img[idx_test]
    y_test = y_img[idx_test]

    # Labels (use 0..K-1)
    labels = list(range(int(np.max(y_img)) + 1))

    rows = []

    # ---- Logistic Regression (expects 2D features) ----
    logreg_path = os.path.join(project_dir, "logreg_image_model.pkl")
    if os.path.exists(logreg_path):
        logreg = joblib.load(logreg_path)

        # flatten images for logreg
        
        X_test_lr = X_test.reshape(X_test.shape[0], -1)

        # (optional) scale pixel range if your images are 0..255
        # comment out if you already pre-normalized before saving X_img.npy
        if X_test_lr.max() > 1.5:
            X_train_lr = X_train_lr / 255.0
            X_test_lr = X_test_lr / 255.0

        y_pred = logreg.predict(X_test_lr)

        print("\n[Image] Logistic Regression")
        acc, macro = print_summary_row("LogReg (image)", y_test, y_pred)
        print(classification_report(y_test, y_pred, digits=4))

        out_cm = os.path.join(results_dir, "cm_image_logreg.png")
        pretty_confusion_matrix(y_test, y_pred, "Image - Logistic Regression", out_cm, labels=labels)
        rows.append(("Logistic Regression", acc, macro))
    else:
        print(f"Missing: {logreg_path}")

    # ---- CNN (expects 4D images) ----
    cnn_paths = [
        os.path.join(project_dir, "cnn_emotion_model.keras"),
        os.path.join(project_dir, "cnn_emotion_model.h5"),
    ]
    cnn_path = next((p for p in cnn_paths if os.path.exists(p)), None)

    if cnn_path:
        cnn = load_model(cnn_path)

        X_test_cnn = X_test.astype(np.float32)
        if X_test_cnn.max() > 1.5:
            X_test_cnn = X_test_cnn / 255.0

        y_pred = predict_keras_class(cnn, X_test_cnn)

        print("\n[Image] CNN")
        acc, macro = print_summary_row("CNN (image)", y_test, y_pred)
        print(classification_report(y_test, y_pred, digits=4))

        out_cm = os.path.join(results_dir, "cm_image_cnn.png")
        pretty_confusion_matrix(y_test, y_pred, "Image - CNN", out_cm, labels=labels)
        rows.append(("CNN", acc, macro))
    else:
        print("Missing CNN model: cnn_emotion_model.keras or cnn_emotion_model.h5")

    table_print("TABLE A — Image Emotion (Test Set)", rows)


def evaluate_audio_models(project_dir, results_dir):
    print("\n\n#############################")
    print("AUDIO MODELS EVALUATION")
    print("#############################")

    # Data
    X_audio = np.load(os.path.join(project_dir, "data", "X_audio.npy"))
    y = np.load(os.path.join(project_dir, "data", "y_audio.npy"))

    # Split
    # Load saved test indices
    idx_test = np.load(os.path.join(project_dir, "data", "audio_test_indices.npy"))

    #  Build train indices as "everything not in test"
    idx_all = np.arange(len(y))
    idx_train = np.setdiff1d(idx_all, idx_test)

    # Create train + test splits (same split every time)
    X_train = X_audio[idx_train]
    y_train = y[idx_train]

    X_test = X_audio[idx_test]
    y_test = y[idx_test]

    labels = list(range(int(np.max(y)) + 1))
    rows = []

    # ---- Logistic Regression (expects 2D features) ----
    logreg_path = os.path.join(project_dir, "logreg_audio_model.pkl")
    if os.path.exists(logreg_path):
        logreg = joblib.load(logreg_path)

        # Flatten audio if needed
        X_test_lr = X_test
        if X_test_lr.ndim > 2:
            X_test_lr = X_test_lr.reshape(X_test_lr.shape[0], -1)

        y_pred = logreg.predict(X_test_lr)

        print("\n[Audio] Logistic Regression")
        acc, macro = print_summary_row("LogReg (audio)", y_test, y_pred)
        print(classification_report(y_test, y_pred, digits=4))

        out_cm = os.path.join(results_dir, "cm_audio_logreg.png")
        pretty_confusion_matrix(y_test, y_pred, "Audio - Logistic Regression", out_cm, labels=labels)
        rows.append(("Logistic Regression", acc, macro))
    else:
        print(f"Missing: {logreg_path}")

    # Normalize audio ONLY for deep models
    X_train_n, X_test_n = normalize_audio_for_deep_models(X_train, X_test)

    # ---- LSTM ----
    lstm_paths = [
        os.path.join(project_dir, "lstm_emotion_model.keras"),
        os.path.join(project_dir, "lstm_emotion_model.h5"),
    ]
    lstm_path = next((p for p in lstm_paths if os.path.exists(p)), None)

    if lstm_path:
        lstm = load_model(lstm_path)
        y_pred = predict_keras_class(lstm, X_test_n)

        print("\n[Audio] LSTM (normalized)")
        acc, macro = print_summary_row("LSTM (audio)", y_test, y_pred)
        print(classification_report(y_test, y_pred, digits=4))

        out_cm = os.path.join(results_dir, "cm_audio_lstm.png")
        pretty_confusion_matrix(y_test, y_pred, "Audio - LSTM (Normalized)", out_cm, labels=labels)
        rows.append(("LSTM (normalized)", acc, macro))
    else:
        print("Missing LSTM model: lstm_emotion_model.keras or lstm_emotion_model.h5")

    # ---- GRU ----
    gru_path = os.path.join(project_dir, "gru_emotion_model.keras")
    if os.path.exists(gru_path):
        gru = load_model(gru_path)
        y_pred = predict_keras_class(gru, X_test_n)

        print("\n[Audio] GRU (normalized)")
        acc, macro = print_summary_row("GRU (audio)", y_test, y_pred)
        print(classification_report(y_test, y_pred, digits=4))

        out_cm = os.path.join(results_dir, "cm_audio_gru.png")
        pretty_confusion_matrix(y_test, y_pred, "Audio - GRU (Normalized)", out_cm, labels=labels)
        rows.append(("GRU (normalized)", acc, macro))
    else:
        print(f"Missing: {gru_path}")

    # ---- 1D CNN ----
    cnn1d_candidates = [
        os.path.join(project_dir, "cnn1d_emotion_model.keras"),
        os.path.join(project_dir, "cnn1d_audio_model.keras"),
    ]
    cnn1d_path = next((p for p in cnn1d_candidates if os.path.exists(p)), None)

    if cnn1d_path:
        cnn1d = load_model(cnn1d_path)
        y_pred = predict_keras_class(cnn1d, X_test_n)

        print("\n[Audio] 1D CNN (normalized)")
        acc, macro = print_summary_row("CNN1D (audio)", y_test, y_pred)
        print(classification_report(y_test, y_pred, digits=4))

        out_cm = os.path.join(results_dir, "cm_audio_cnn1d.png")
        pretty_confusion_matrix(y_test, y_pred, "Audio - 1D CNN (Normalized)", out_cm, labels=labels)
        rows.append(("1D CNN (normalized)", acc, macro))
    else:
        print("Missing 1D CNN model: cnn1d_emotion_model.keras or cnn1d_audio_model.keras")

    table_print("TABLE B — Audio Emotion (Test Set)", rows)


def main():
    # Your screenshot shows "CS Seminar Final Project" is the main folder
    project_dir = os.path.dirname(__file__)
    results_dir = os.path.join(project_dir, "results")
    ensure_dir(results_dir)

    print(f"Project dir: {project_dir}")
    print(f"Results dir: {results_dir}")

    evaluate_image_models(project_dir, results_dir)
    evaluate_audio_models(project_dir, results_dir)

    print("\n Done. Check the results/ folder for confusion matrix images.\n")


if __name__ == "__main__":
    main()