from tensorflow.keras import layers, Model, Input
from models.cnn_model import build_cnn_model
from models.lstm_model import build_lstm_model

def build_multimodal_model(img_shape=(48,48,1), audio_shape=(173,13), num_classes=6):
    image_input = Input(shape=img_shape, name='image_input')
    audio_input = Input(shape=audio_shape, name='audio_input')

    cnn = build_cnn_model(img_shape)
    lstm = build_lstm_model(audio_shape)

    image_features = cnn(image_input)
    audio_features = lstm(audio_input)

    combined = layers.concatenate([image_features, audio_features])
    x = layers.Dense(64, activation='relu')(combined)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=[image_input, audio_input], outputs=output)
    return model
