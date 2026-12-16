#!/bin/bash

set -e  # Exit on error

# Detect OS and set Python command accordingly
if [[ "$OSTYPE" == "msys" ]]; then
    PYTHON_CMD="python"
else
    PYTHON_CMD="python3"
fi

# ========== CONFIG ==========

DATA_DIR="data"
VECTORIZER_DIR="vectorizer"
DIM_REDUCTION_DIR="dim_reduction"
MODELS_DIR="models"
EVALUATION_DIR="evaluation"

INPUT_PARQUET="../../Data/final_data.parquet"
LABELLED_DATA="../../Data/liar.csv"

# Output files
SPLIT_DATA="$DATA_DIR/trained_models/split_data.pkl"

TFIDF_DATA="$VECTORIZER_DIR/trained_models/tf-idf_data.pkl"
TFIDF_MODEL="$VECTORIZER_DIR/trained_models/tf-idf.pkl"

SVD_DATA="$DIM_REDUCTION_DIR/trained_models/truncated_svd_data.pkl"
SVD_MODEL="$DIM_REDUCTION_DIR/trained_models/truncated_svd.pkl"

MODEL_TFIDF="$MODELS_DIR/trained_models/feedforward.pkl"
MODEL_SVD="$MODELS_DIR/trained_models/feedforward_svd.pkl"
MODEL_SVM="$MODELS_DIR/trained_models/svm.pkl"

# ========== FUNCTIONS ==========

run_split_data() {
  if [ -f "$SPLIT_DATA" ]; then
    echo "Split data already exists. Skipping."
  else
    echo "Running data split..."
    cd "$DATA_DIR"
    $PYTHON_CMD split_data.py "$INPUT_PARQUET"
    cd ..
  fi
}

run_vectorizer() {
  if [ -f "$TFIDF_DATA" ]; then
    echo "Vectorized data already exists. Skipping."
  else
    echo "Running TF-IDF vectorizer..."
    cd "$VECTORIZER_DIR"
    $PYTHON_CMD tf-idf.py "../$SPLIT_DATA"
    cd ..
  fi
}

run_svd() {
  if [ -f "$SVD_DATA" ]; then
    echo "SVD data already exists. Skipping."
  else
    echo "Running Truncated SVD..."
    cd "$DIM_REDUCTION_DIR"
    $PYTHON_CMD truncated_svd.py "../$TFIDF_DATA"
    cd ..
  fi
}

run_model_tfidf() {
  if [ -f "$MODEL_TFIDF" ]; then
    echo "TF-IDF model already exists. Skipping."
  else
    echo "Training model (TF-IDF input)..."
    cd "$MODELS_DIR"
    $PYTHON_CMD feedforward.py "../$TFIDF_DATA"
    cd ..
  fi
}

run_model_svd() {
  if [ -f "$MODEL_SVD" ]; then
    echo "SVD model already exists. Skipping."
  else
    echo "Training model (SVD input)..."
    cd "$MODELS_DIR"
    $PYTHON_CMD feedforward_svd.py "../$SVD_DATA"
    cd ..
  fi
}

run_model_svm() {
  if [ -f "$MODEL_SVM" ]; then
    echo "SVM model already exists. Skipping."
  else
    echo "Training model (SVM)..."
    cd "$MODELS_DIR"
    $PYTHON_CMD svm.py "../$TFIDF_DATA"
    cd ..
  fi
}

run_evaluation_tfidf() {
  echo "Running evaluation (TF-IDF)..."
  cd "$EVALUATION_DIR"
  $PYTHON_CMD evaluation.py "../$TFIDF_DATA" "../$MODEL_TFIDF"
  $PYTHON_CMD liar_eval.py "$LABELLED_DATA" "../$TFIDF_MODEL" None "../$MODEL_TFIDF"
  cd ..
}

run_evaluation_svd() {
  echo "Running evaluation (SVD)..."
  cd "$EVALUATION_DIR"
  $PYTHON_CMD evaluation.py "../$SVD_DATA" "../$MODEL_SVD"
  $PYTHON_CMD liar_eval.py "$LABELLED_DATA" "../$TFIDF_MODEL" "../$SVD_MODEL" "../$MODEL_SVD"
  cd ..
}

run_evaluation_svm() {
  echo "Running evaluation (SVM)..."
  cd "$EVALUATION_DIR"
  $PYTHON_CMD evaluation.py "../$TFIDF_DATA" "../$MODEL_SVM"
  $PYTHON_CMD liar_eval.py "$LABELLED_DATA" "../$TFIDF_MODEL" None "../$MODEL_SVM"
  cd ..
}

run_cross_validation() {
  MODEL_NAME="$1"
  MODEL_PATH=""
  INPUT_DATA="$TFIDF_DATA"  # default

  echo "Running cross-validation on: $MODEL_NAME"

  if [[ "$MODEL_NAME" == "feedforward" ]]; then
    MODEL_PATH="$MODEL_TFIDF"
  elif [[ "$MODEL_NAME" == "svm" ]]; then
    MODEL_PATH="$MODEL_SVM"
  else
    echo "Unknown model type: $MODEL_NAME"
    exit 1
  fi

  cd "$MODELS_DIR"
  $PYTHON_CMD cross_validation.py "../$INPUT_DATA" "$MODEL_NAME"
  cd ..
}

# ========== MAIN ==========

MODE="$1"
MODEL="$2"

if [[ "$MODE" == "feedforward_svd" ]]; then
  echo "Running full pipeline: TF-IDF + SVD + Model"
  run_split_data
  run_vectorizer
  run_svd
  run_model_svd
  run_evaluation_svd

elif [[ "$MODE" == "feedforward_tfidf" ]]; then
  echo "Running simplified pipeline: TF-IDF Only + Model"
  run_split_data
  run_vectorizer
  run_model_tfidf
  run_evaluation_tfidf

elif [[ "$MODE" == "svm" ]]; then
  echo "Running SVM pipeline"
  run_split_data
  run_vectorizer
  run_model_svm
  run_evaluation_svm

elif [[ "$MODE" == "cross-validate" ]]; then
  echo "Running cross-validation pipeline"
  run_split_data
  run_vectorizer

  if [[ "$MODEL" == "feedforward" ]]; then
    run_cross_validation "feedforward"
  elif [[ "$MODEL" == "svm" ]]; then
    run_cross_validation "svm"
  else
    echo "Invalid model name for cross-validation: $MODEL"
    echo "Expected: 'feedforward' or 'svm'"
    exit 1
  fi

else
  echo "Invalid or missing mode."
  echo "Usage: ./pipeline.sh [tfidf|svd|svm|cross-validate] [model]"
  exit 1
fi

echo "Pipeline completed successfully."
