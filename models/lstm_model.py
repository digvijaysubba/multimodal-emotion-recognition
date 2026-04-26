# models/lstm_model.py
from tensorflow.keras import layers, models

def build_lstm_model(input_shape=(173, 13), num_classes=7):
    """
    LSTM classifier for MFCC sequences shaped like (timesteps=173, features=13).
    Returns a Keras model (architecture only).
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),

        layers.LSTM(64),
        layers.Dropout(0.2),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),

        layers.Dense(num_classes, activation='softmax')
    ])
    return model
