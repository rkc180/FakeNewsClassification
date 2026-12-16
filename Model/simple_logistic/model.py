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
    df = pd.read_parquet("Data/final_data.parquet")
    #df = pd.read_parquet("Data/merged_with_bbc_final.parquet")
    df.dropna(subset=['content'], inplace=True)
    # Print the balance of fake and reliable articles

    print("Balance of article types:")
    print(df['type'].value_counts(normalize=True))
    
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

    # Load the liar.csv file
    liar_df = pd.read_csv("Data/liar.csv")
    liar_df.dropna(subset=['content'], inplace=True)
    # Transform the content using the same vectorizer
    X_liar = vectorizer.transform(liar_df['content'])
    y_liar = liar_df['type']
    # Evaluate the model on the liar dataset
    y_liar_pred = model.predict(X_liar)
    liar_accuracy = accuracy_score(y_liar, y_liar_pred)
    liar_precision = precision_score(y_liar, y_liar_pred, pos_label=posLabel)
    liar_recall = recall_score(y_liar, y_liar_pred, pos_label=posLabel)
    liar_f1 = 2 * (liar_precision * liar_recall) / (liar_precision + liar_recall)
    sklearn = f1_score(y_liar, y_liar_pred, pos_label=posLabel)
    print(f"Liar Dataset Precision: {liar_precision}")
    print(f"Liar Dataset Recall: {liar_recall}")
    print(f"Liar Dataset F1 Score (MANUEL): {liar_f1}")
    print(f"Liar Dataset F1 Score (sklearn): {sklearn}")
    print(f"Liar Dataset Accuracy: {liar_accuracy}")
    print("Liar Dataset Classification Report:")
    print(classification_report(y_liar, y_liar_pred))

    # Print the normalized confusion matrix for the test set
    test_conf_matrix = confusion_matrix(y_test, y_test_pred, normalize='true')
    print("Normalized Confusion Matrix (Test Set):")
    print(test_conf_matrix)
    # Plot the normalized confusion matrix for the test set
    plt.figure(figsize=(3, 3))
    plt.imshow(test_conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Fake News Corpus")
    cbar = plt.colorbar()

    tick_marks = np.arange(len(model.classes_))
    plt.xticks(tick_marks, model.classes_, rotation=45)
    plt.yticks(tick_marks, model.classes_)

    for i in range(test_conf_matrix.shape[0]):
        for j in range(test_conf_matrix.shape[1]):
            plt.text(j, i, f"{test_conf_matrix[i, j]:.2f}",
                     horizontalalignment="center",
                     color="white" if test_conf_matrix[i, j] > 0.5 else "black")
    plt.gca().invert_xaxis()
    plt.gca().invert_yaxis()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig("test_confusion_matrix.png")

    # Print the normalized confusion matrix for the liar dataset
    liar_conf_matrix = confusion_matrix(y_liar, y_liar_pred, normalize='true')
    print("Normalized Confusion Matrix (Liar Dataset):")
    print(liar_conf_matrix)
    # Plot the normalized confusion matrix for the liar dataset
    plt.figure(figsize=(3, 3))
    plt.imshow(liar_conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Liar Dataset")
    cbar = plt.colorbar()

    tick_marks = np.arange(len(model.classes_))
    plt.xticks(tick_marks, model.classes_, rotation=45)
    plt.yticks(tick_marks, model.classes_)

    for i in range(liar_conf_matrix.shape[0]):
        for j in range(liar_conf_matrix.shape[1]):
            plt.text(j, i, f"{liar_conf_matrix[i, j]:.2f}",
                     horizontalalignment="center",
                     color="white" if liar_conf_matrix[i, j] > 0.5 else "black")

    plt.gca().invert_xaxis()
    plt.gca().invert_yaxis()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig("liar_confusion_matrix.png")


if __name__ == "__main__":
    run_simple_model()
    