import os
import sys
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint, WandbEvalCallback
from sklearn.metrics import accuracy_score, recall_score, f1_score
from split_data import SplitData

def feedforward_svd(data: SplitData):
    # X_train_reduced.shape = (num_train_samples, n_components)
    input_dim = data.X_train.shape[1]
    tf.random.set_seed(data.split_seed)

    # Build the model
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')  # Output layer for binary classification.
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    
    model.compile(optimizer=optimizer,
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    class_weight = {0: 1.2, 1: 1.2}
        
    
    # Train the model.
    model.fit(data.X_train, data.y_train,
              validation_data=(data.X_val, data.y_val),
              epochs=10,
              batch_size=64,
              class_weight=class_weight,
              verbose=1)
    
    return model

if __name__ == "__main__":
    
    if len(sys.argv) != 2:
        print("Usage: SplitData object that contains vectorized splits as .pkl file>")
        sys.exit(1)
        
    file_path = sys.argv[1]
    valid_extension = ".pkl"

    if not file_path.lower().endswith(valid_extension):
        print(f"Error: The file must be a .pkl file")
        sys.exit(1)
    
    data = joblib.load(file_path)

    if data is not None:
        model = feedforward_svd(data)
        filename = os.path.basename(__file__).strip(".py")
        save_name_model = f"{filename}.pkl"
        save_name_data = f"{filename}_data.pkl"
        print(f"Saving fitted model as {save_name_model}")
        save_dir = 'trained_models'
        os.makedirs(save_dir, exist_ok=True)
        # Save the fitted model
        model_path = os.path.join(save_dir, save_name_model)
        data_path = os.path.join(save_dir, save_name_data)
        joblib.dump(model, model_path)
        joblib.dump(data, data_path)