import os
import sys
import joblib
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from split_data import SplitData

def svm(data: SplitData):
    model = LinearSVC(C=0.7360884633603945, penalty='l1', max_iter=1000)
    
    # Train the model using the training split.
    model.fit(data.X_train, data.y_train)
    
    return model

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python svm_model.py <path_to_SplitData.pkl>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    valid_extension = ".pkl"
    
    if not file_path.lower().endswith(valid_extension):
        print("Error: The file must be a .pkl file")
        sys.exit(1)
    
    # Load the SplitData object (which contains X_train, y_train, X_val, y_val)
    data = joblib.load(file_path)
    
    if data is not None:
        model = svm(data)
        filename = os.path.basename(__file__).strip(".py")
        save_name_model = f"{filename}.pkl"
        save_name_data = f"{filename}_data.pkl"
        print(f"Saving fitted model as {save_name_model}")
        save_dir = 'trained_models'
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, save_name_model)
        data_path = os.path.join(save_dir, save_name_data)
        joblib.dump(model, model_path)
        joblib.dump(data, data_path)
