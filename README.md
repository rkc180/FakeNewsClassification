# Fake News Classification

A machine learning project comparing logistic regression, feedforward neural networks, and support vector machines for fake news classification, with an emphasis on out-of-distribution generalization.

## Overview

This project investigates machine learning methods for fake news classification. It compares logistic regression, feedforward neural networks, and support vector machines (SVMs), using different feature representations and model configurations. The project includes data preprocessing, exploratory data analysis, model training, and both in-distribution and out-of-distribution (OOD) evaluation. The [Fake News Corpus](https://github.com/several27/FakeNewsCorpus) is used for model training and in-distribution evaluation, while the external [LIAR dataset](https://huggingface.co/datasets/ucsbai/liar) is used exclusively for out-of-distribution evaluation to investigate how well the models generalize beyond the training data distribution. The project also investigates the impact of augmenting the training dataset with approximately 800 news articles scraped from BBC.

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Implementation](#implementation)
- [Testing](#testing)
- [Results & Performance](#results--performance)

## Features

- Data cleaning, preprocessing, and exploratory data analysis.
- Logistic regression with baseline, domain-based, and metadata-based variations.
- Text vectorization using TF-IDF and dimensionality reduction using SVD.
- Feedforward neural network and SVM classification pipelines.
- Cross-validation of feedforward neural networks and SVM classifiers.
- Confusion matrix visualization for model performance evaluation.
- In-distribution evaluation on the original dataset and out-of-distribution evaluation on the external LIAR dataset.
- Training dataset augmentation with additional scraped BBC news articles.
- Tests for data cleaning and preprocessing.

## Tech Stack

| Category | Technologies |
| --- | --- |
| Programming language | Python |
| Environment management | Conda |
| Pipeline execution | Bash |
| Machine learning | Logistic regression, feedforward neural networks, SVM |
| Feature extraction | TF-IDF, SVD |
| Key Python libraries | pandas, NumPy, scikit-learn, Matplotlib |

## Architecture

The project is organized into a data processing stage and model-specific pipelines. Each pipeline defines the steps required to transform the data, train a classifier, and evaluate its performance.

```mermaid
flowchart TD
    A[Raw dataset] --> B[Data cleaning and preprocessing]
    B --> C[Processed data]
    C --> D[Exploratory data analysis]
    C --> E[Logistic regression models]
    C --> F[Feature extraction]
    F --> G[Feedforward neural networks]
    F --> H[Support vector machine]
    E --> I[Model evaluation]
    G --> I
    H --> I
    J[External LIAR dataset] --> K[Out-of-distribution evaluation]
    I --> L[In-distribution evaluation]
    I --> K
```

## Project Structure

The following tree shows the files and directories referenced in the execution instructions:

```text
data_miners/
├── Data/                          # Project datasets
│   └── test_data.csv              # Subset of the original dataset
├── Processing/                    # Data preprocessing and exploration
│   ├── processing.py              # Data cleaning and preprocessing
│   └── data_exploration.py        # Exploratory data analysis
├── Model/                         # Machine learning models and pipelines
│   ├── simple_logistic/           # Logistic regression experiments
│   │   ├── model.py               # Baseline logistic regression
│   │   ├── modelWithDomain.py     # Logistic regression with domain features
│   │   ├── modelWithMetaData.py   # Logistic regression with metadata features
│   │   └── simpleModelBBC.py      # Logistic regression experiment using added BBC news data
│   └── pipeline.sh                # Model training and evaluation pipelines
├── Tests/                         # Data preprocessing tests
│   └── tests.ipynb                # Data cleaning and processing tests
├── environment.yml                # Conda environment and dependencies
└── README.md                      # Project documentation
```

## Getting Started

### Prerequisites

- Conda
- Bash (for running the model pipelines)
- The original `995,000_rows.csv` dataset from the [Fake News Corpus](https://github.com/several27/FakeNewsCorpus), a subset of it, or a compatible dataset.

### Installation

Navigate to the root directory of the project and create a Conda environment using the provided `environment.yml` file:

```bash
conda env create -n data_miners -f environment.yml
conda activate data_miners
```

### Data Preparation

The project uses the following datasets:

| Dataset | Purpose | Download |
| --- | --- | --- |
| [Fake News Corpus](https://github.com/several27/FakeNewsCorpus) (`995,000_rows.csv`) | Model training and in-distribution evaluation | See GitHub repository |
| [LIAR](https://huggingface.co/datasets/ucsbai/liar) | External out-of-distribution evaluation only | [Download dataset (ZIP)](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) |

The LIAR dataset ([Wang, 2017](https://aclanthology.org/P17-2067/)) contains approximately 12,800 manually labeled short statements collected from PolitiFact. Unlike the news articles in the training dataset, these statements provide a distinct evaluation domain.

Place the original dataset in the `Data/` directory. The dataset must be either the original `995,000_rows.csv` dataset or a subset of it.

The repository includes `Data/test_data.csv`, containing the first 1,000 rows of the original dataset, as a smaller alternative.

From the project root, run:

```bash
python3 Processing/processing.py <name_of_dataset.csv>
```

For example:

```bash
python3 Processing/processing.py test_data.csv
```

Processing the full dataset requires considerable time and memory, but completing preprocessing in advance saves time when running subsequent experiments.

Use `python` instead of `python3` on Windows if required by your environment.

## Usage

### Data Exploration

From the project root, execute the following command to reproduce the exploratory data analysis:

```bash
python3 Processing/data_exploration.py <name_of_dataset.csv>
```

### Logistic Regression

Run the following scripts individually from the project root to reproduce the logistic regression experiments:

```bash
python3 Model/simple_logistic/model.py
python3 Model/simple_logistic/modelWithDomain.py
python3 Model/simple_logistic/modelWithMetaData.py
python3 Model/simple_logistic/simpleModelBBC.py
```

### Model Pipelines

Navigate to the `Model/` directory from the project root:

```bash
cd Model
```

Run the desired pipeline individually:

| Pipeline | Command |
| --- | --- |
| Feedforward neural network with TF-IDF | `bash ./pipeline.sh feedforward_tfidf` |
| Feedforward neural network with SVD | `bash ./pipeline.sh feedforward_svd` |
| Support vector machine | `bash ./pipeline.sh svm` |
| Feedforward neural network cross-validation | `bash ./pipeline.sh cross-validate feedforward` |
| SVM cross-validation | `bash ./pipeline.sh cross-validate svm` |

**Important:** Run only one pipeline at a time. All pipelines except cross-validation display confusion matrices. Close the plot windows to allow the script to continue.

## Implementation

### Dataset Augmentation

Approximately 800 news articles from BBC were labeled as reliable, processed using the existing preprocessing pipeline, and added to the training dataset to investigate their impact on logistic regression performance.

### Feature Extraction

The project investigates different representations of news articles:

- **TF-IDF:** Represents text numerically by weighting terms according to their frequency within documents and across the corpus.
- **SVD:** Reduces the dimensionality of the input representation used in one of the feedforward neural network pipelines.
- **Domain information and metadata:** Additional features investigated through variations of the logistic regression model.

### Classification Models

| Model | Description |
| --- | --- |
| Logistic regression | Baseline classifier and variations incorporating domain information or metadata. |
| Feedforward neural network | Evaluated using both TF-IDF and SVD input representations. |
| Support vector machine | Alternative classification model evaluated through a dedicated pipeline. |

### Model Evaluation

Model evaluation is integrated into the pipelines. Confusion matrices are used to visualize classification outcomes, and cross-validation is available for the feedforward neural network and SVM classifiers. The evaluation distinguishes between two settings:

- **In-distribution (ID) evaluation:** Evaluate the models on held-out data from the original dataset, representing the same data source as the training data.
- **Out-of-distribution (OOD) evaluation:** Evaluate the trained models on the independent LIAR dataset, which is not used for training and contains short fact-checked statements rather than news articles. This assesses how well the learned classifiers generalize to a different data distribution.

## Testing

The tests for data cleaning and preprocessing are located in `Tests/tests.ipynb`.

Open the notebook and execute all cells. The tests pass when no output is produced.

## Results & Performance

### Model Performance

The models were evaluated using the F1 score, with fake news as the positive class.

| Model | In-distribution F1 | Out-of-distribution F1 |
| --- | ---: | ---: |
| Logistic regression (baseline) | 94.86% | **59.2%** |
| Logistic regression with domain features | **99.34%** | — |
| Logistic regression with metadata features | 94.83% | — |
| Logistic regression with additional BBC data | 94.74% | — |
| Feedforward neural network (TF-IDF) | 96.4% | 56.1% |
| Feedforward neural network (SVD) | 95.1% | — |
| Support vector machine | 95.5% | 56.2% |

In-distribution evaluation was performed on the held-out test set from the Fake News Corpus, while out-of-distribution evaluation was performed on the external LIAR dataset. A dash indicates that the model was not evaluated on LIAR. The best-performing advanced model on the original dataset (the feedforward neural network with TF-IDF), the support vector machine (SVM), and the baseline logistic regression model were evaluated on the LIAR dataset.

### Cross-Validation

Cross-validation was performed to assess the sensitivity of the advanced models to different data splits.

| Model | Mean F1 Score |
| --- | ---: |
| Feedforward neural network | 96.2% |
| Support vector machine | 95.2% |

### Key Findings

- Including domain information increased the logistic regression F1 score to 99.34%. However, this result should be interpreted with caution, as the model relies on the strong association between publishing domains and class labels rather than the actual content of the articles,
- Reducing the input dimensionality from 10,000 to 300 using truncated SVD reduced the neural network's F1 score by only 1.3 percentage points.
- All models evaluated on the LIAR dataset exhibited a substantial performance drop, demonstrating limited out-of-distribution generalization.
- Logistic regression achieved the highest out-of-distribution F1 score of 59.2%, despite being the simplest model.
- The average processed text length differs substantially between the Fake News Corpus (267 tokens) and LIAR (11 tokens), suggesting that differences in text length may contribute to the observed distribution shift.

The results highlight the importance of evaluating machine learning models beyond their training distribution, as strong in-distribution performance does not necessarily translate into strong cross-domain generalization.
