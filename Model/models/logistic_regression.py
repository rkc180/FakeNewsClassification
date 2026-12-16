import os
import sys
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score
from split_data import SplitData

def logistic_regression_model(data: SplitData):
    model = LogisticRegression(class_weight={0: 1.0, 1: 1.0}, solver='lbfgs', random_state=data.split_seed)
    
    # Train the model using the training split from the SplitData object.
    model.fit(data.X_train, data.y_train)
    
    return model

if __name__ == "__main__":
    # Check that a single argument (path to the SplitData .pkl file) is provided.
    if len(sys.argv) != 2:
        print("Usage: python logistic_regression.py <path_to_SplitData.pkl>")
        sys.exit(1)
        
    file_path = sys.argv[1]
    valid_extension = ".pkl"
    
    if not file_path.lower().endswith(valid_extension):
        print("Error: The file must be a .pkl file")
        sys.exit(1)
    
    # Load the SplitData object.
    data = joblib.load(file_path)
    
    if data is not None:
        # Train the logistic regression model.
        model = logistic_regression_model(data)
        
        # Define filenames for saving the model and data.
        filename = os.path.basename(__file__).strip(".py")
        save_name_model = f"{filename}.pkl"
        save_name_data = f"{filename}_data.pkl"
        print(f"Saving fitted model as {save_name_model}")
        
        # Create the save directory if it doesn't exist.
        save_dir = 'trained_models'
        os.makedirs(save_dir, exist_ok=True)
        
        # Save the fitted model and the SplitData object.
        model_path = os.path.join(save_dir, save_name_model)
        data_path = os.path.join(save_dir, save_name_data)
        joblib.dump(model, model_path)
        joblib.dump(data, data_path)
