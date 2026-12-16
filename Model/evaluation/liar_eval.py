import sys
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import clean
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from split_data import SplitData, split_data

def liar_eval(dataset, vectorizer, dim_reducer, model):
    df_liar = pd.read_csv(dataset)
    X_liar_text = df_liar['content'].apply(lambda text: clean.composed_clean(text))
    X_liar_text = X_liar_text.apply(lambda word_list: " ".join(word_list))
    X_liar_text = X_liar_text.values
    y_liar:np.array = df_liar['type'].values

    #convert labels (fake,reliable) to (0,1)
    re_labeler = np.vectorize(lambda x: 0 if x == "reliable" else 1)
    y_liar = re_labeler(y_liar)

    # Transform the LIAR text using the pre-fitted TF-IDF vectorizer
    X_liar_vec = vectorizer.transform(X_liar_text)

    # optionally dimensionality using the pre-fitted SVD transformer
    X_liar_reduced = dim_reducer.transform(X_liar_vec) if dim_reducer != None else X_liar_vec

    # Use the already trained model to get predictions on the LIAR dataset.
    y_pred_probs_liar = model.predict(X_liar_reduced)
    y_pred_liar = (y_pred_probs_liar > 0.5).astype(int).flatten()

    # Compute performance metrics.
    accuracy_liar = accuracy_score(y_liar, y_pred_liar)
    recall_liar = recall_score(y_liar, y_pred_liar)
    f1_liar = f1_score(y_liar, y_pred_liar)

    print("LIAR Dataset Metrics:")
    print("Accuracy:", accuracy_liar)
    print("Recall:", recall_liar)
    print("F1 Score:", f1_liar)

    # Print the raw counts
    print("Class Counts:")
    print(df_liar['type'].value_counts())

    # Print the relative percentages
    print("\nClass Percentages:")
    print(df_liar['type'].value_counts(normalize=True) * 100)

    # Compute and print the confusion matrix.
    cm = confusion_matrix(y_liar, y_pred_liar, normalize='true')
    print("Confusion Matrix:")
    print(cm)

    fpr, tpr, thresholds = roc_curve(y_liar, y_pred_probs_liar)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(3, 3))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("LIAR Dataset")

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
    if len(sys.argv) != 5:
        print("""Usage: 1: path to csv \n
                        2: path to vectorizer
                        3: path to reducer
                        4: path to model""")
        sys.exit(1)
        
    file_path_data = sys.argv[1]
    file_path_vectorizer = sys.argv[2]
    file_path_dim_reducer = sys.argv[3]
    file_path_model = sys.argv[4]
    valid_extensions = (".pkl",".csv")

    if not file_path_data.lower().endswith(valid_extensions) and file_path_model.lower().endswith(valid_extensions):
        print(f"Error: The files must be a .pkl file")
        sys.exit(1)
    
    data = file_path_data
    vectorizer = joblib.load(file_path_vectorizer) 
    dim_reducer = joblib.load(file_path_dim_reducer) if file_path_dim_reducer != "None" else None
    model = joblib.load(file_path_model)

    if data is not None and model is not None:
        liar_eval(data, vectorizer, dim_reducer, model)
