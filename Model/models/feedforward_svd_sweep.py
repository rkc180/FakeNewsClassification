import feedforward_sweep
import joblib

if __name__ == "__main__":
    data = joblib.load("../dim_reduction/trained_models/truncatedSVD_split.pkl")
    model = feedforward_sweep.feedforward(data)