# Decision Tree Classifier — ID3 Algorithm

A from-scratch implementation of the ID3 decision tree algorithm in Python using only NumPy.

Developed as part of CS 349 (Machine Learning) at Northwestern University.

## Overview

This project implements a binary decision tree classifier that supports both binary and continuous attributes. The tree is built using the ID3 algorithm, selecting splits by maximizing **information gain** (measured via Gini impurity reduction) at each node.

## Implementation

### Core Algorithm (`src/decision_tree.py`)

- **`DecisionTree`** — Recursive ID3 tree builder and predictor
  - Splits on binary attributes at threshold 0.5
  - Splits on continuous attributes at the median
  - Stops recursion when labels are pure, data is empty, or all attributes are exhausted
- **`information_gain`** — Computes purity gain for a candidate attribute split
- **`gini_impurity`** — Measures label impurity in a dataset partition

### Evaluation Metrics (`src/metrics.py`)

| Metric | Description |
|--------|-------------|
| Confusion matrix | 2×2 matrix of TP, TN, FP, FN counts |
| Accuracy | Fraction of correctly classified examples |
| Precision & Recall | With zero-division handling |
| F1 score | Harmonic mean of precision and recall |

### ML Pipeline (`src/experiment.py`)

End-to-end workflow: load CSV data → train/test split → fit → predict → evaluate accuracy.

### Baseline (`src/predict_mode.py`)

A `PredictMode` classifier that always predicts the most frequent class label — used as a baseline to benchmark the decision tree.

### NumPy Foundations (`src/numpy_practice.py`)

Vectorized implementations of common array operations using NumPy broadcasting, boolean indexing, and advanced slicing — no Python loops.

## Datasets

The `data/` directory contains several benchmark datasets:

| Dataset | Description |
|---------|-------------|
| `play-tennis.csv` | Classic decision tree example |
| `ivy-league.csv` | Admissions classification |
| `xor-easy.csv` / `xor-hard.csv` | Non-linearly separable XOR patterns |
| `circles-easy.csv` / `circles-hard.csv` | Concentric circle distributions |
| `blobs.csv` | Gaussian blob clusters |

## Usage

```bash
# Install dependencies (conda)
conda env create -f environment.yml
conda activate cs349

# Or with uv
uv sync

# Run an experiment
python -c "
from src.experiment import run
accuracy = run('data/ivy-league.csv', 'decision_tree', fraction=0.8)
print(f'Accuracy: {accuracy:.3f}')
"

# Run tests
python -m pytest tests/
```

## Tech Stack

- Python 3
- NumPy (sole dependency for core implementation)
