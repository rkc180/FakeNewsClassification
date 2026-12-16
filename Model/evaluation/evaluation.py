import joblib
from matplotlib import pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import os
import sys
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, f1_score
from split_data import SplitData

def evaluate(data: SplitData, model):
    # Get predictions on the test set
    # model.predict returns probabilities; convert them to binary predictions with threshold 0.5.
    y_pred_probs = model.predict(data.X_test)
    y_pred = (y_pred_probs > 0.5).astype(int)

    # Ensure y_pred is a flat array
    y_pred = y_pred.flatten()

    # Compute additional metrics using scikit-learn.
    accuracy = accuracy_score(data.y_test, y_pred)
    recall = recall_score(data.y_test, y_pred)
    f1 = f1_score(data.y_test, y_pred)

    print("Test Accuracy:", accuracy)
    print("Test F1 Score:", f1)

    # Compute and print the confusion matrix.
    cm = confusion_matrix(data.y_test, y_pred, normalize='true')
    print("Confusion Matrix:")
    print(cm)

    # Plot the confusion matrix.
    plt.figure(figsize=(3, 3))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Fake News Corpus")

    cbar = plt.colorbar()

    classes = ["reliable", "fake"]
    tickmarks = np.arange(len(classes))
    plt.xticks(tickmarks, classes, rotation=45)
    plt.yticks(tickmarks, classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f"{cm[i, j]:.2f}",
                     horizontalalignment="center",
                     color="white" if cm[i, j] > 0.5 else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()

    # plt.figure(figsize=(8, 6))
    # plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    # plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random guess')
    # plt.xlim([0.0, 1.0])
    # plt.ylim([0.0, 1.05])
    # plt.xlabel('False Positive Rate')
    # plt.ylabel('True Positive Rate')
    # plt.title('Receiver Operating Characteristic (ROC) Curve')
    # plt.legend(loc="lower right")
    plt.show()

if __name__ == "__main__":
    
    if len(sys.argv) != 3:
        print("Usage: SplitData object that contains vectorized splits as .pkl file, and model as .pkl file>")
        sys.exit(1)
        
    file_path_data = sys.argv[1]
    file_path_model = sys.argv[2]
    valid_extension = ".pkl"

    if not file_path_data.lower().endswith(valid_extension) and file_path_model.lower().endswith(valid_extension):
        print(f"Error: The files must be a .pkl file")
        sys.exit(1)
    
    data = joblib.load(file_path_data)
    model = joblib.load(file_path_model)

    if data is not None and model is not None:
        evaluate(data, model)

