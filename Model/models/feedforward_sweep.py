import os
import sys
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint, WandbEvalCallback
from sklearn.metrics import accuracy_score, recall_score, f1_score
from split_data import SplitData
import wandb

def feedforward(data: SplitData):
    wandb.init()
    config = wandb.config

    input_dim = data.X_train.shape[1]

    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        Dropout(config.dropout_rate),
        Dense(64, activation='relu'),
        Dropout(config.dropout_rate),
        Dense(64, activation='relu'),
        Dropout(config.dropout_rate),
        Dense(32, activation='relu'),
        Dropout(config.dropout_rate),
        Dense(1, activation='sigmoid')  # Output layer for binary classification.
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    
    model.compile(optimizer=optimizer,
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    class_weight = {0: config.class_weight0, 1: config.class_weight1}
    
    callbacks = [
        WandbMetricsLogger(),
        WandbModelCheckpoint(filepath="trained_models/model_checkpoint.keras")
        # Removed WandbEvalCallback
    ]
        
    
    # Train the model.
    model.fit(data.X_train, data.y_train,
              validation_data=(data.X_val, data.y_val),
              epochs=config.epochs,
              batch_size=config.batch_size,
              class_weight=class_weight,
              callbacks=callbacks,
              verbose=1)
    
    return model

if __name__ == "__main__":
    data = joblib.load("../vectorizer/trained_models/vectorized_split.pkl")
    model = feedforward(data)
