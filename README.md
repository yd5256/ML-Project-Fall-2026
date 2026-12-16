
# Pokémon TCG Winner Prediction

**CSCI 3345: Machine Learning | Boston College | Fall 2026**

**Team:** Yavuz Damkaci, Dominic Chen, Jason Jung

## Overview

This project explores whether machine learning models can predict the winner of a Pokémon Trading Card Game (TCG) match from the current state of the game.

Our main research question is:

**How early in a Pokémon TCG game can machine learning models accurately predict the eventual winner?**

We treat this as a binary classification problem. At different turns in a match, the models use information about the current game state to predict whether Player 1 or Player 2 will eventually win.

## Dataset

We use publicly available [Pokémon TCG AI Battle episode datasets](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index) from Kaggle. These datasets contain full AI-vs-AI game replays and final match results.

For the current experiments, we sampled **1,000 games** evenly across five daily datasets from **August 18–22, 2026**. One drawn game was excluded because the project uses a binary winner label, leaving:

- **999 usable games**
- **13,800 turn-level game-state snapshots**
- **493 Player 1 wins and 506 Player 2 wins**
- **17 numerical input features**

Each replay is converted into one snapshot for each game turn. Extracted features include:

- Prize cards remaining
- Hand size
- Deck size
- Number of Pokémon in play
- Active Pokémon HP
- Total Pokémon HP
- Attached Energy
- Active Pokémon status conditions
- Which player went first

The target variable, `p1_wins`, is 1 when Player 1 eventually wins and 0 when Player 2 wins.

The raw replay files are not included in the repository because of their size. The processed dataset used for the current experiments is included in `data/processed/`.

## Data Split and Evaluation

Games are split by complete match rather than by individual turn snapshots so that snapshots from the same game never appear in multiple splits.

The current split is:

| Split | Games | Percentage |
|---|---:|---:|
| Training | 699 | 70% |
| Validation | 150 | 15% |
| Testing | 150 | 15% |

The test set is reserved for final evaluation and is not used for model training or hyperparameter selection.

Our primary evaluation metric is **accuracy**. The evaluation script also calculates precision, recall, F1 score, and macro-F1.

The main evaluation script reports validation results at Turns **2, 4, 6, 8, and 10**, which are reached by at least 80% of games.

Extended modeling experiments evaluate accuracy across Turns 1–15. Five-fold cross-validation is performed at Turns 4, 8, and 12 using training games only.

## Models

The project currently implements the following models.

### 1. Majority Baseline

Predicts whichever player wins most frequently in the training data.

This provides a simple reference for evaluating whether more advanced models learn meaningful relationships.

### 2. Prize-card Baseline

Predicts that the player with fewer Prize cards remaining will eventually win.

This baseline uses a simple Pokémon-specific heuristic rather than a learned classifier.

### 3. Prize-only Logistic Regression

Uses only the two players' remaining Prize-card counts.

This allows us to evaluate the predictive value of Prize-card information without other game-state features.

### 4. Full Logistic Regression (L2)

Uses all 17 game-state features.

Features are standardized before training, and the model uses L2 regularization.

### 5. L1-Regularized Logistic Regression

Uses all 17 game-state features with L1 regularization.

L1 regularization can reduce some feature coefficients to zero, making it useful for feature selection and interpretation.

We compare regularization strengths of `C = 0.01, 0.1, 1.0, 10.0`.

### 6. Decision Tree

Uses a decision tree classifier to capture nonlinear relationships between game-state features.

The default maximum depth is 3.

Additional experiments compare depths of 2, 3, 4, 5, and 6.

### 7. PyTorch Neural Network

Implements a feedforward neural network in PyTorch.

The default architecture is:

- Input layer: 17 numerical game-state features
- Hidden layer: 16 neurons with ReLU activation
- Output layer: 1 neuron producing a binary-classification logit

Training uses:

- Adam optimizer with learning rate 0.001
- Binary cross-entropy with logits
- Mini-batches of size 32
- Maximum of 100 epochs
- Early stopping with patience of 10 epochs
- Standardization fitted on training examples only

An internal 80/20 training split is used for early stopping, keeping the official validation and test sets separate.

A sigmoid function converts the output logit into the predicted probability of Player 1 winning.

The project originally used TensorFlow for the neural network but subsequently migrated to PyTorch.

## Experiments

### Experiment Labels

Scripts and result files refer to these feature-set experiments:

| Label | Dataset | Features |
|---|---|---|
| A | Original 999 games | 17 game-state features (`src/models.py`, `src/evaluate.py`) |
| B | Expanded 4,992 games | Same 17 game-state features |
| C | Expanded 4,992 games | B + 8 active-Pokémon card features (`src/models_expanded.py`) |
| D | Expanded 4,992 games | C + 6 combat features (`src/models_combat.py`) |

B, C, and D share one game-level split (`data/processed/game_splits_expanded.csv`: 3,494 train, 749 validation, 749 test).

### Accuracy Across Game Turns

Models are trained and evaluated separately at each turn.

This lets us investigate how prediction accuracy changes as more information about a match becomes available.

Results are saved in:

`results/model_accuracy.csv`

### Five-Fold Cross-Validation

We perform stratified five-fold cross-validation using only the training games at Turns 4, 8, and 12.

The experiment compares:

- L1 logistic regression
- L2 logistic regression
- Decision tree
- Neural networks with 8, 16, and 32 hidden neurons

Cross-validation results are saved in:

`results/cross_validation.csv`

### Neural Network Learning Curves

Training and internal validation loss are recorded for neural networks at Turns 4, 8, and 12.

These curves help identify overfitting and evaluate the effect of early stopping.

The results are saved in:

`results/nn_learning_curves_turn_4.csv`

`results/nn_learning_curves_turn_8.csv`

`results/nn_learning_curves_turn_12.csv`

### Dropout Regularization

We compare neural network dropout rates of:

- 0.0 (no dropout)
- 0.1
- 0.2

The experiment uses 16 hidden neurons and five-fold cross-validation at Turns 4, 8, and 12.

Dropout did not consistently improve prediction accuracy, so the default configuration retains a dropout rate of 0.0.

### Feature Importance and Ablation

We analyze which features contribute to predictions using:

- Logistic regression coefficients
- Decision tree feature importance
- Feature-group ablation

Feature ablation removes one group of features at a time, retrains logistic regression, and compares validation accuracy against the full-feature model.

The feature groups include Prize cards, HP, Energy, hand/deck size, Pokémon count, status conditions, and first-player information.

### Exploratory Data Analysis

Exploratory analysis uses **training games only**, avoiding the use of held-out test outcomes when investigating feature relationships.

The visualizations include:

- Number of games reaching each turn
- Player 1 win rate by Prize-card advantage
- Player 1 win rate by HP advantage
- Player 1 win rate by Energy advantage

These analyses help us understand the dataset and identify relationships between game-state features and eventual match outcomes.

### Prediction Error Analysis

We analyze L1 logistic regression accuracy based on Prize-card advantage at Turns 4, 8, and 12.

Game states are grouped into:

- Either player ahead on Prize cards
- Prize-card counts tied

This investigates whether model accuracy depends on how evenly matched the players are.

The analysis uses the training and validation sets, leaving the test set untouched.

## Preliminary Results

### Validation Accuracy at Turn 8

| Model | Accuracy |
|---|---:|
| Prize-card baseline | 55.6% |
| Prize-only logistic regression | 65.3% |
| Decision tree | 64.6% |
| L2 logistic regression | 69.4% |
| L1 logistic regression | **70.1%** |
| PyTorch neural network (16 neurons) | 69.4% |

These results are based on 144 validation games.

### Five-Fold Cross-Validation Accuracy

| Model | Turn 4 | Turn 8 | Turn 12 |
|---|---:|---:|---:|
| L1 logistic regression | 60.6% | 68.2% | 74.6% |
| L2 logistic regression | 60.4% | 68.1% | 74.1% |
| Decision tree | 56.5% | 62.0% | 70.4% |
| Neural network (8 neurons) | 59.0% | 69.0% | 74.9% |
| Neural network (16 neurons) | 59.5% | 68.2% | 74.1% |
| Neural network (32 neurons) | 56.4% | 67.9% | 74.6% |

Logistic regression and neural networks perform comparably overall. The differences among the strongest configurations are generally small.

### Dropout Comparison

| Turn | Dropout 0.0 | Dropout 0.1 | Dropout 0.2 |
|---|---:|---:|---:|
| 4 | 59.5% | 58.5% | 58.5% |
| 8 | 68.2% | 67.3% | 67.3% |
| 12 | 74.1% | 73.6% | 74.4% |

Adding dropout did not consistently improve cross-validation accuracy.

### Error Analysis: Prize-card Advantage

| Turn | Either Player Ahead | Tied |
|---|---:|---:|
| 4 | 59.5% | 51.8% |
| 8 | 74.5% | 59.5% |
| 12 | 65.2% | 76.2% |

At Turn 8, L1 logistic regression achieves higher accuracy when one player has a Prize-card advantage.

The relationship reverses at Turn 12, but the tied category contains only 21 validation games, so this result should be interpreted cautiously.

### Main Findings

1. Predicting the eventual winner is difficult during the earliest game turns.
2. Prediction accuracy generally improves as more of the game unfolds.
3. Full-feature logistic regression substantially outperforms the simple Prize-card baseline by Turn 8.
4. The PyTorch neural network performs competitively, but greater complexity has not consistently improved accuracy.
5. Early stopping helps limit overfitting, while additional dropout provides little benefit in the current experiments.
6. Model accuracy depends on game-state conditions, not just the current turn.

These findings are preliminary and based on validation or cross-validation results. Final test-set evaluation remains to be completed.

## Repository Structure

```text
ML-Project-Fall-2026/
├── data/
│   ├── mock/                 # Synthetic data used during development
│   ├── processed/            # Processed game states and shared splits
│   └── raw/                  # Raw Kaggle replays (ignored by Git)
│
├── figures/
│   ├── eda/                  # Training-data exploratory figures
│   └── model_results/        # Model comparison and experiment figures
│
├── outputs/                  # Main evaluation tables and summaries
├── results/                  # Extended experiment CSVs
│
├── src/
│   ├── preprocess.py         # Replay preprocessing and feature extraction
│   ├── models.py             # Model training, PyTorch NN, and experiments
│   ├── evaluate.py           # Game splitting, metrics, and evaluation
│   ├── error_analysis.py     # Prize-card prediction error analysis
│   ├── plot_eda.py           # Training-data exploratory visualizations
│   └── plot_results.py       # Model experiment visualizations
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Python 3.12 is used for the current development environment.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python3 -m pip install -r requirements.txt
```

The project requires NumPy, pandas, scikit-learn, Matplotlib, and PyTorch.

## Reproducing the Results

The processed dataset and existing game-level split are included in the repository.

The raw replay files are not required to reproduce the current modeling experiments.

All commands below should be run from the repository root.

### 1. Check the Dataset and Splits

```bash
python3 src/evaluate.py
```

This validates the processed dataset and game-level split and prints summary statistics.

### 2. Generate Main Evaluation Results

```bash
python3 src/evaluate.py results
```

Results are saved in `outputs/`.

The current evaluation script reports the majority baseline, Prize-card baseline, Prize-only logistic regression, full logistic regression, and decision tree.

L1 logistic regression and the PyTorch neural network are evaluated separately in `models.py` and have not yet been integrated into this main evaluation table.

### 3. Run Extended Model Experiments

```bash
python3 src/models.py
```

This runs per-turn model comparisons, five-fold cross-validation, neural network training, regularization experiments, and feature analyses.

Results are saved in `results/`.

### 4. Run Prediction Error Analysis

```bash
python3 src/error_analysis.py
```

This generates Prize-card state error-analysis results using training and validation data.

### 5. Generate Model Figures

```bash
python3 src/plot_results.py
```

Figures are saved in `figures/model_results/`.

### 6. Generate Exploratory Figures

```bash
python3 src/plot_eda.py
```

Exploratory analysis uses the training split only.

Figures are saved in `figures/eda/`.

### Re-running Preprocessing

If the raw Kaggle replay files are available locally in `data/raw/`, preprocessing can be rerun using:

```bash
python3 src/preprocess.py
```

This generates:

`data/processed/game_states.csv`

The existing shared game-level split must also be kept consistent with the processed dataset. Replacing the dataset without updating the split assignments can invalidate the evaluation pipeline.

## Team Responsibilities

- **Yavuz Damkaci:** Data collection, replay preprocessing, and game-state feature extraction
- **Dominic Chen:** Model implementation, neural network training, model comparisons, cross-validation, feature analysis, exploratory visualizations, and error analysis
- **Jason Jung:** Game-level splitting, evaluation metrics, checkpoint selection, and result reporting

All team members contribute to interpreting the findings and preparing the final report and presentation.

## Current Status

As of December 2026, the repository includes:

- A processed dataset of 999 games and 13,800 game-state snapshots
- A fixed game-level training, validation, and test split
- Baseline models, logistic regression, and decision tree classifiers
- A PyTorch feedforward neural network with early stopping
- Five-fold cross-validation experiments
- Neural network learning curves and dropout experiments
- Feature importance and feature ablation analysis
- Training-only exploratory data visualizations
- Prize-card prediction error analysis
- Validation metrics and generated experiment figures

### Remaining Work

1. Integrate L1 logistic regression and the PyTorch neural network into the main evaluation pipeline.
2. Decide whether to expand the dataset beyond the current 999 games.
3. Finalize model configurations using training and validation results.
4. Evaluate the selected models on the held-out test set.
5. Complete the final project report and presentation.

Additional experiments, such as gradient boosting or further neural network tuning, may be considered if time permits but are not required for the current modeling pipeline.

## References

- [Pokémon TCG AI Battle Episodes — Kaggle](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index)
- [PTCGABC Engine Documentation](https://matsuoinstitute.github.io/cabt/)
