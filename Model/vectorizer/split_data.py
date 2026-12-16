import sys
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

class SplitData:
    def __init__(self, 
                 X_train, 
                 X_val, 
                 X_test,
                 y_train,
                 y_val,
                 y_test,
                 split_seed):
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        self.split_seed = split_seed

def prepare_dataset(dataset):
    try:
        print(dataset)
        df = pd.read_parquet(dataset)
        print("read dataset")
        # Assuming y is an array of strings like "fake" and "reliable"
        y_numeric = np.where(df["type"] == "fake", 1, 0)
        # Then split using these numeric labels:
        X = df["content"].values
        y = y_numeric  # now y is numeric (0 or 1)
        return X, y
    except:
         print("Error reading data")
         return None, None

def split_data(X, y, split_seed):
    try:
        # First split: 80% train, 20% temp
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=split_seed,
            stratify=y
        )
        # Second split: of that 20% temp, half (10% overall) goes to val, half (10%) to test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            random_state=split_seed,
            stratify=y_temp
        )

        split_object = SplitData(
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            split_seed=split_seed
            )

        return split_object
    except:
         print("Error splitting data") 
         return None



if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
                print("Usage: python script.py <file.csv|file.tsv|file.parquet>")
                sys.exit(1)
            
        file_path = sys.argv[1]
        valid_extensions = (".csv", ".tsv", ".parquet")

        if not file_path.lower().endswith(valid_extensions):
            print(f"Error: The file must be a .csv, .tsv, or .parquet file.")
            sys.exit(1)

        X, y = prepare_dataset(file_path)
        if X is not None and y is not None:
            split_object = split_data(X, y, 42)

        save_name = "split_data.pkl"
        print(f"Saving split data object as {save_name}")
        # Create the directory if it doesn't exist
        save_dir = 'trained_models'
        os.makedirs(save_dir, exist_ok=True)
        # Save the fitted model
        model_path = os.path.join(save_dir, save_name)
        joblib.dump(split_object, model_path)
    except:
         print("Error saving split-data object")
