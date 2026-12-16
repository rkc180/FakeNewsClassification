import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import ast
import wandb
from scipy.sparse import hstack
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def run_simple_model():
    # Load the data
    df = pd.read_parquet("Data/merged_with_bbc_final.parquet")
    #df = pd.read_parquet("Data/merged_with_bbc_final.parquet")
    df.dropna(subset=['content'], inplace=True)
    
    # Split the data into training, validation, and test sets
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['type'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['type'])

    # Print the sizes of the splits
    print(f"Training set size: {len(train_df)}")
    print(f"Validation set size: {len(val_df)}")
    print(f"Test set size: {len(test_df)}")

    # Sum up the splits and print it
    total_size = len(train_df) + len(val_df) + len(test_df)
    print(f"Total dataset size: {total_size}")

    # Combine the content and domain features
    vectorizer = CountVectorizer(max_features=10000)
    X_train = vectorizer.fit_transform(train_df['content'])
    X_val = vectorizer.transform(val_df['content'])
    X_test = vectorizer.transform(test_df['content'])
    
    # Get the labels
    y_train = train_df['type']
    y_val = val_df['type']
    y_test = test_df['type']

    model = LogisticRegression(
        C=0.02,  # Regularization strength (default)
        penalty='l2',  # Norm used in the penalization (default)
        solver='liblinear',  # Algorithm to use in the optimization problem (default)
        max_iter=500,  # Maximum number of iterations (default)
        random_state=42,  # Seed for reproducibility (default)
        class_weight='balanced'
    )
    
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