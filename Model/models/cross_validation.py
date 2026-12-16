import sys
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from scipy.sparse import vstack, hstack
import tensorflow as tf
from feedforward import feedforward  
from svm import svm
from split_data import SplitData  
import joblib

def cross_validate_model(data: SplitData, model_type):

    X = vstack((data.X_train, data.X_val))
    y = np.concatenate([data.y_train, data.y_val], axis=0)

    print(np.shape(data.X_train))
    print(np.shape(data.X_val))
    print(np.shape(X))
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.split_seed)
    
    accuracies = []
    precisions = []
    recalls = []
    f1s = []
    
    fold = 1
    for train_index, val_index in skf.split(X, y):
        print(f"Processing Fold {fold}...")
        
        X_train_fold = X[train_index]
        y_train_fold = y[train_index]
        X_val_fold = X[val_index]
        y_val_fold = y[val_index]
        new_data = SplitData(X_train=X_train_fold,
                             X_val=X_val_fold,
                             y_train=y_train_fold,
                             y_val=y_val_fold,
                             X_test=data.X_test,
                             y_test=data.y_test,
                             split_seed=data.split_seed)
        
        # Build a new model for each fold
        if model_type == "feedforward":
            model = feedforward(new_data)
        elif model_type == "svm":
            model = svm(new_data)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        
        # Predict on the validation fold.
        y_pred_probs = model.predict(X_val_fold)
        y_pred = (y_pred_probs > 0.5).astype(int).flatten()
        
        # Compute metrics.
        acc = accuracy_score(y_val_fold, y_pred)
        prec = precision_score(y_val_fold, y_pred)
        rec = recall_score(y_val_fold, y_pred)
        f1_val = f1_score(y_val_fold, y_pred)
        
        print(f"Fold {fold}: Accuracy = {acc:.4f}, Precision = {prec:.4f} ,Recall = {rec:.4f}, F1 = {f1_val:.4f}")
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1_val)
        
        fold += 1
    
    avg_accuracy = np.mean(accuracies)
    avg_prec = np.mean(precisions)
    avg_recall = np.mean(recalls)
    avg_f1 = np.mean(f1s)
    
    print("\nCross-validation Results:")
    print("Average Accuracy:", avg_accuracy)
    print("Average Recall:", avg_recall)
    print("Average F1 Score:", avg_f1)
    
    return avg_accuracy, avg_prec, avg_recall, avg_f1

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: SplitData object that contains vectorized splits as .pkl file, and model as .pkl file>")
        sys.exit(1)
        
    file_path_data = sys.argv[1]
    model_type = sys.argv[2]
    if model_type not in ["feedforward", "svm"]:
        print(f"Unsupported model type: {model_type}. Use 'feedforward' or 'svm'.")
        sys.exit(1)

    valid_extension = ".pkl"

    if not file_path_data.lower().endswith(valid_extension):
        print(f"Error: The file must be a .pkl file")
        sys.exit(1)
    
    data = joblib.load(file_path_data)

    if data is not None and model_type is not None:
        cross_validate_model(data, model_type)
