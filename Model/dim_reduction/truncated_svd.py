import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from split_data import SplitData

def truncatedSVD(vectorized_data_split: SplitData):
    svd = TruncatedSVD(n_components=300, n_iter=15, random_state=vectorized_data_split.split_seed)
    X_train_reduced = svd.fit_transform(vectorized_data_split.X_train)
    X_val_reduced = svd.transform(vectorized_data_split.X_val)
    X_test_reduced = svd.transform(vectorized_data_split.X_test)
    # Since tf-idf vectors will be very sparse, the total variance is expected to a bit low after dimensionality reduction
    print(svd.explained_variance_ratio_.sum())

    #return X_train_reduced, X_val_reduced, X_test_reduced
    return svd, SplitData(X_train_reduced,
                     X_val_reduced,
                     X_test_reduced,
                     vectorized_data_split.y_train,
                     vectorized_data_split.y_val,
                     vectorized_data_split.y_test,
                     vectorized_data_split.split_seed)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: SplitData object that contains vectorized splits as .pkl file>")
        sys.exit(1)
        
    file_path = sys.argv[1]
    valid_extension = ".pkl"

    if not file_path.lower().endswith(valid_extension):
        print(f"Error: The file must be a .pkl file")
        sys.exit(1)
    
    previous_data_split = joblib.load(file_path)

    if previous_data_split is not None:
        svd, new_split = truncatedSVD(previous_data_split)
        filename = os.path.basename(__file__)
        filename = os.path.splitext(filename)[0]  # Remove .py extension
        save_name_model = f"{filename}.pkl"
        save_name_data = f"{filename}_data.pkl"
        print(f"Saving fitted model as {save_name_model}, \n and new split object as {save_name_data}")
        # Create the directory if it doesn't exist
        save_dir = 'trained_models'
        os.makedirs(save_dir, exist_ok=True)
        # Save the fitted model
        model_path = os.path.join(save_dir, save_name_model)
        split_object_path = os.path.join(save_dir, save_name_data)
        joblib.dump(svd, model_path)
        joblib.dump(new_split, split_object_path)