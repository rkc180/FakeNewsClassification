import sys
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from split_data import SplitData

def vectorize(data_split: SplitData):
    # Limit the vocabulary to the top 10,000 most frequent terms,
    # and ignore words that appear in fewer than 5 documents.
    vectorizer = CountVectorizer(max_features=10000, min_df=5)
    # We learn the parameters for the transformation on the test set
    X_train_vec = vectorizer.fit_transform(data_split.X_train)
    print(f"vocab size: {vectorizer.vocabulary_.__len__()}")

    # Now we use these parameters to apply the same transformation to the validation and test-data
    X_val_vec = vectorizer.transform(data_split.X_val)
    X_test_vec = vectorizer.transform(data_split.X_test)

    #return vectorizer, X_train_vec, X_val_vec, X_test_vec
    return vectorizer, SplitData(X_train_vec,
                     X_val_vec,
                     X_test_vec,
                     data_split.y_train,
                     data_split.y_val,
                     data_split.y_test,
                     data_split.split_seed)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python script.py <file.csv|file.tsv|file.parquet>")
        sys.exit(1)
        
    file_path = sys.argv[1]
    valid_extension = ".pkl"

    if not file_path.lower().endswith(valid_extension):
        print(f"Error: The file must be a .pkl file")
        sys.exit(1)
    
    prev_data_split = joblib.load(file_path)

    if prev_data_split is not None:
        vectorizer, new_split = vectorize(prev_data_split)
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
        joblib.dump(vectorizer, model_path)
        joblib.dump(new_split, split_object_path)