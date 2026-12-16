import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import ast
import wandb
from scipy.sparse import hstack
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)

def run_simple_model():
    # Load the data
    df = pd.read_parquet("Data/final_data.parquet")
    # Print the first 5 content field and types
    
    # Split the data into training, validation, and test sets
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['type'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['type'])

    # Print the sizes of the splits
    print(f"Training set size: {len(train_df)}")
    print(f"Validation set size: {len(val_df)}")
    print(f"Test set size: {len(test_df)}")


    # Add a new column for the URL density in the content
    train_df['num_count'] = train_df['content'].apply(lambda x: x.count('|url|') / len(x.split()) if len(x.split()) > 0 else 0)
    val_df['num_count'] = val_df['content'].apply(lambda x: x.count('|url|') / len(x.split()) if len(x.split()) > 0 else 0)
    test_df['num_count'] = test_df['content'].apply(lambda x: x.count('|url|') / len(x.split()) if len(x.split()) > 0 else 0)

    # Add a new column for the number density (number of |num| occurrences per word)
    train_df['num_density'] = train_df['content'].apply(lambda x: x.count('|num|') / len(x.split()) if len(x.split()) > 0 else 0)
    val_df['num_density'] = val_df['content'].apply(lambda x: x.count('|num|') / len(x.split()) if len(x.split()) > 0 else 0)
    test_df['num_density'] = test_df['content'].apply(lambda x: x.count('|num|') / len(x.split()) if len(x.split()) > 0 else 0)

    # Add a new column for the length of the content
    train_df['content_length'] = train_df['content'].apply(len)
    val_df['content_length'] = val_df['content'].apply(len)
    test_df['content_length'] = test_df['content'].apply(len)

    # Normalize the content length
    scaler = StandardScaler()
    train_df['content_length'] = scaler.fit_transform(train_df[['content_length']])
    val_df['content_length'] = scaler.transform(val_df[['content_length']])
    test_df['content_length'] = scaler.transform(test_df[['content_length']])


    vectorizer = CountVectorizer(max_features=10000)
    X_train = vectorizer.fit_transform(train_df['content'])
    X_val = vectorizer.transform(val_df['content'])
    X_test = vectorizer.transform(test_df['content'])

    # Combine the vectorized content with the additional features
    X_train = hstack([
        X_train,
        np.array(train_df[['num_count', 'num_density', 'content_length']])
    ])
    X_val = hstack([
        X_val,
        np.array(val_df[['num_count', 'num_density', 'content_length']])
    ])
    X_test = hstack([
        X_test,
        np.array(test_df[['num_count', 'num_density', 'content_length']])
    ])

    # Get the labels
    y_train = train_df['type']
    y_val = val_df['type']
    y_test = test_df['type']

    # Train a logistic regression classifier
    model = LogisticRegression(
        C=0.02,  # Regularization strength  brug 0.02
        penalty='l2',  # Norm used in the penalization
        solver='liblinear',  # Algorithm to use in the optimization problem
        max_iter=500,  # Maximum number of iterations
        random_state=42  # Seed for reproducibility
    )
    # Train the model using the combined data
    model.fit(X_train, y_train)
    posLabel = "fake"
    # Evaluate the model on the validation set
    y_val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred, pos_label=posLabel)
    val_precision = precision_score(y_val, y_val_pred, pos_label=posLabel)
    val_recall = recall_score(y_val, y_val_pred, pos_label=posLabel)
    print(f"Validation Precision: {val_precision}")
    print(f"Validation Recall: {val_recall}")
    print(f"Validation F1 Score: {val_f1}")
    print(f"Validation Accuracy: {val_accuracy}")
    print("Validation Classification Report:")
    print(classification_report(y_val, y_val_pred))

    # Evaluate the model on the test set
    y_test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, pos_label=posLabel)
    test_precision = precision_score(y_test, y_test_pred, pos_label=posLabel)
    test_recall = recall_score(y_test, y_test_pred, pos_label=posLabel)
    print(f"Test Precision: {test_precision}")
    print(f"Test Recall: {test_recall}")
    print(f"Test F1 Score: {test_f1}")
    print(f"Test Accuracy: {test_accuracy}")
    print("Test Classification Report:")
    print(classification_report(y_test, y_test_pred))


if __name__ == "__main__":
    run_simple_model()
    