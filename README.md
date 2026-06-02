# Machine Learning Algorithms from Scratch

From-scratch implementations of core machine learning algorithms using only NumPy. No scikit-learn or PyTorch — every model is built from first principles.

Developed across five projects in CS 349 (Machine Learning) at Northwestern University.

---

## Algorithms

### [Decision Tree](decision-tree/) — ID3 Algorithm
Recursive binary decision tree with information gain (Gini impurity) for attribute selection. Supports binary and continuous attributes via median splitting.

Key files: `src/decision_tree.py`, `src/metrics.py`

### [Regression & Perceptron](regression/)
- **Linear Regression** — closed-form and gradient descent solutions
- **Logistic Regression** — sigmoid activation, binary cross-entropy loss, gradient descent
- **Perceptron** — online learning with the classic Rosenblatt update rule
- **Custom Transforms** — feature engineering pipeline

Key files: `src/regression.py`, `src/logistic_regression.py`, `src/perceptron.py`

### [Neural Network](neural-network/)
Modular feedforward neural network built from scratch:
- Dense layers with configurable activations
- Forward and backward pass (manual backpropagation)
- Loss functions: MSE, cross-entropy
- Regularization: L1, L2, dropout

Key files: `src/layers.py`, `src/model.py`, `src/loss.py`, `src/regularization.py`

### [Naive Bayes & EM](naive-bayes/)
- **Naive Bayes Classifier** — multinomial and Gaussian variants with Laplace smoothing
- **Naive Bayes with EM** — semi-supervised learning using the Expectation-Maximization algorithm
- **Sparse Matrix Operations** — efficient text feature representations

Key files: `src/naive_bayes.py`, `src/naive_bayes_em.py`

### [KNN & Reinforcement Learning](reinforcement-learning/)
- **K-Nearest Neighbors** — with multiple distance metrics (Euclidean, cosine, etc.)
- **Multi-Armed Bandit** — epsilon-greedy and UCB exploration strategies
- **Q-Learning** — tabular Q-learning on a simple grid environment

Key files: `src/k_nearest_neighbor.py`, `src/q_learning.py`, `src/multi_armed_bandit.py`

---

## Running Any Module

```bash
# Install dependencies (conda)
conda env create -f <module>/environment.yml
conda activate cs349

# Or with uv
cd <module> && uv sync

# Run tests for a module
cd <module> && python -m pytest tests/
```

## Tech Stack

- Python 3
- NumPy — sole dependency for all core implementations
