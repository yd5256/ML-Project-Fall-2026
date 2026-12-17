# Pokémon TCG Winner Prediction

**CSCI 3345: Machine Learning | Boston College | Fall 2026**

**Team:** Yavuz Damkaci, Dominic Chen, Jason Jung

## Overview

**How early in a Pokémon Trading Card Game (TCG) match can machine learning models accurately predict the eventual winner?**

We formulate winner prediction as a binary classification problem using snapshots of the game state. At each checkpoint turn, a model predicts whether Player 1 or Player 2 will eventually win, using only the information available at that point in the replay. We investigate how predictive accuracy changes throughout a game, whether additional data and features improve performance, and when the models become confident enough to make reliable predictions.

## Dataset and features

The data come from the publicly available [Pokémon TCG AI Battle Episodes Index](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index) on Kaggle. The replays contain AI-vs-AI matches, game states, and final outcomes. We sampled games across five daily datasets from August 18–22, 2026, using equal sample sizes per day. Draws and unusable games are excluded.

| Dataset | Sampled replays | Usable games | Turn snapshots |
|---|---:|---:|---:|
| Original | 1,000 | 999 | 13,800 |
| Expanded | 5,000 | 4,992 | 67,696 |

The original dataset contains 493 Player 1 wins and 506 Player 2 wins; the expanded dataset contains 2,627 Player 1 wins and 2,365 Player 2 wins. The expanded dataset is a larger sample from the same five dates, not a strict superset of the original dataset. Each row represents one game at one turn. The binary target, `p1_wins`, is 1 if Player 1 eventually wins and 0 if Player 2 wins.

### Feature sets

| Experiment | Dataset | Features | Description |
|---|---|---:|---|
| A | Original | 17 | Original game-state features |
| B | Expanded | 17 | Same features as A, with more training data |
| C | Expanded | 25 | B + eight active-Pokémon metadata features |
| D | Expanded | 31 | C + six combat-state features |

The 17 original features include both players' remaining Prize cards, hand size, deck size, Pokémon in play, active Pokémon HP, total Pokémon HP, attached Energy, active Pokémon status, and an indicator for which player went first.

The Pokémon-enriched features add each player's active Pokémon's maximum HP, retreat cost, ability indicator, and maximum printed fixed attack damage. The combat-enriched features add each active Pokémon's remaining HP fraction, attached Energy count, and an indicator for whether its printed attack Energy cost can be met. These are simplified representations, not a full simulator of attack legality or damage effects.

Game IDs, replay dates, turn numbers, card identifiers, split assignments, and winner labels are not model input features. Card identifiers are used for metadata lookup. Expanded models handle missing numerical values through training-fitted imputation with missingness indicators. The counts in the table refer to the input feature columns before preprocessing.

### Data splits and evaluation

All splits are at the **game level**, so snapshots from a single game do not appear in multiple partitions of the same dataset. The fixed splits are approximately 70% training, 15% validation, and 15% testing, stratified by winner.

| Dataset | Training | Validation | Assigned test |
|---|---:|---:|---:|
| Original | 699 | 150 | 150 |
| Expanded | 3,494 | 749 | 749 |

The split files are committed in `data/processed/` and must be preserved when reproducing the experiments. Training is used to fit models; validation is used for comparing models, feature sets, and configurations. The principal checkpoints are turns 2, 4, 6, 8, and 10, reached by approximately 80% or more of the games in each dataset. Extended experiments also examine other turns. Only games reaching a particular turn are evaluated at that turn.

Accuracy is our primary metric. We also report balanced accuracy where available, precision, recall, F1, and macro-F1. Standardization and imputation are fitted on training data, and neural networks use an internal training-only split for early stopping.

### Final test-set overlap correction

Because the two datasets were sampled from the same five dates, 219 game IDs appear in both. Of the 749 games originally assigned to the expanded test set, 41 also appear in the original dataset (28 original training games, 7 original validation games, and 6 original test games). To avoid reusing previously available games as independent test evidence, we exclude **all 41 overlapping games** from the final expanded test evaluation.

The final eligible test set contains **708 unique games**, with fewer games at later checkpoints as matches end. The expanded training and validation partitions and the preselected model configurations are unchanged. The corrected evaluation supersedes the earlier expanded test result; no further model or feature selection is performed using the test scores.

## Models

- **Majority baseline:** Predicts the most frequent winner in the training games.
- **Prize-card baseline:** Predicts the player with fewer remaining Prize cards (ties predict Player 1).
- **Prize-only logistic regression:** Uses only the two players' remaining Prize-card counts.
- **L2 logistic regression:** A regularized linear classifier using the complete feature set under consideration.
- **L1 logistic regression:** A sparse regularized linear classifier; experiments compare regularization strengths.
- **Decision tree:** A nonlinear classifier with a default maximum depth of 3.
- **Neural network:** A PyTorch feedforward network, with a default single hidden layer of 16 ReLU units and one output logit. Training uses Adam (learning rate 0.001), binary cross-entropy with logits, batches of 32, up to 100 epochs, and early stopping with patience 10. A sigmoid converts the logit into a predicted probability.

A separate model is fitted at each checkpoint. The original-data experiments also include five-fold stratified cross-validation on training games at turns 4, 8, and 12, tree-depth and regularization comparisons, neural network width and dropout comparisons, learning curves, and feature importance and ablation.

## Main results

### Final expanded held-out test results

Models and feature subsets were selected using validation results before the corrected test evaluation. The validation and test scores below are from separate sets of games.

| Turn | Selected model | Feature subset | Validation accuracy | Test accuracy | Prize baseline (test) | Gain (pp) | Test macro-F1 | Test games |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2 | Decision tree | B (17) | 53.81% | 55.37% | 53.39% | +1.98 | 0.437 | 708 |
| 4 | Neural network | C without ability (23) | 61.10% | 60.09% | 54.12% | +5.97 | 0.600 | 704 |
| 6 | Neural network | B (17) | 65.29% | 62.68% | 60.20% | +2.48 | 0.626 | 686 |
| 8 | Neural network | C without ability (23) | 73.08% | 72.34% | 65.81% | +6.53 | 0.723 | 658 |
| 10 | L1 logistic regression | C without fixed attack damage (23) | 75.37% | 72.73% | 67.02% | +5.70 | 0.727 | 561 |

The final models outperform the Prize-card heuristic at all five test checkpoints. Prediction is difficult early, but accuracy exceeds 72% by turns 8 and 10. The turn-2 macro-F1 is low despite the modest accuracy advantage, indicating unequal performance across the two winner classes. The larger feature sets do not uniformly outperform the simpler ones.

Results: [frozen validation selections](results/expanded/final_model_selection_validation.csv) and [corrected held-out test results](results/expanded/final_heldout_test.csv).

### Additional experiments

- **Dataset size and feature enrichment:** Compare A–D and ablate groups of the added features. Train on nested subsets of 699, 1,500, 2,500, and 3,494 expanded training games using the same validation partition to examine training-size effects independently of changes in validation data.
- **PCA and clustering:** Fit PCA and K-means on standardized training features and examine the validation games in the resulting representation and clusters. At turn 8, the first two principal components explain only about 29% of the expanded training data's variance, so a two-dimensional projection cannot capture all predictive information.
- **Error analysis:** Examine differences in accuracy between games with tied Prize-card counts and games in which one player leads, along with feature coefficients and ablation results.
- **Cross-date generalization:** Perform leave-one-date-out evaluation within the expanded training partition using the original 17 features and L2 logistic regression. At turn 8, accuracy across the five held-out dates ranges from 67.0% to 71.4%, with a mean of 69.7%. This evaluates variation across the sampled dates, not generalization to an independent future dataset.

### Prediction confidence

The confidence experiments use separate L2 logistic regression models with the 17 original features, fitted on expanded training games and evaluated on expanded validation games at turns 2, 4, 6, 8, 10, 12, and 14. Confidence is the predicted probability of the predicted winner, `max(p, 1 - p)`, where `p` is the probability of a Player 1 win.

- At turn 8, 195 of 702 validation games (27.8%) reach at least 80% confidence, with 87.7% accuracy in that group versus 60.2% among lower-confidence games.
- By turn 14, 454 of 749 validation games (60.6%) reach at least 80% confidence at one or more evaluated checkpoints. Among these games, the median first confident checkpoint is turn 10, and accuracy at the first confident prediction is 88.5%.
- Larger absolute Prize-card, HP, Energy, and Pokémon-in-play gaps are associated with higher confidence at turns 8 and 10. At turn 10, 87.5% of games with a Prize-card gap of at least three reach 80% confidence, compared with 2.7% of games with tied Prize counts.
- Calibration analysis compares mean predicted confidence with observed accuracy in probability bins. Confidence is informative but not perfectly calibrated; for example, at turn 10 the 90–100% confidence bin has a mean confidence of 93.7% and observed accuracy of 88.5%.

The confidence and calibration findings are exploratory validation results, not results from the final selected-model test evaluation. The board-state comparisons describe associations rather than causal effects.

Results are in [`results/confidence/`](results/confidence/) and figures are in [`figures/model_results/`](figures/model_results/).

## Repository structure

```text
ML-Project-Fall-2026/
├── data/
│   ├── mock/                      # Synthetic development data
│   ├── processed/                 # Processed datasets, card features, fixed splits
│   └── raw/                       # Local raw Kaggle files (not tracked)
├── figures/
│   ├── eda/                       # Training-only exploratory figures
│   └── model_results/             # Modeling, confidence, and date-analysis figures
├── outputs/                       # Original evaluation tables, PCA, clustering
│   └── expanded/                  # Expanded evaluation, PCA, clustering
├── results/                       # Original-data modeling experiments
│   ├── expanded/                  # Enriched features, ablations, final results
│   ├── confidence/                # Confidence and calibration analyses
│   └── date_generalization/       # Cross-date evaluation
├── src/                           # Preprocessing, modeling, and analysis scripts
├── download_balanced_replays_resumable.py
├── requirements.txt
└── README.md
```

## Setup and dependencies

Use Python 3.12, the project's development version. Run the commands below from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The Python dependencies listed in `requirements.txt` are NumPy, pandas, scikit-learn, Matplotlib, and PyTorch. Use scikit-learn 1.8.x (or a compatible newer version) for the L1 logistic regression implementation, which uses `l1_ratio=1.0` with the `liblinear` solver. Kaggle's CLI is an additional dependency only if obtaining the raw data.

The committed processed data are sufficient to reproduce the main results without downloading replays. Fixed seeds are used in the modeling scripts; small numerical differences may occur with different library versions or hardware. To record the exact environment used for a reproduction, run `python3 -m pip freeze`.

## Reproducing the results

Run from the repository root with the virtual environment activated. Use the checked-in processed CSVs and split assignments. **Do not recreate the splits or use the test scores to tune models.**

### 1. Verify the data and splits

```bash
python3 src/evaluate.py --dataset original
python3 src/evaluate.py --dataset expanded
```

The default dataset for `evaluate.py` is expanded. This script validates the data and splits and summarizes turn coverage.

### 2. Reproduce the original-data experiments (A)

```bash
python3 src/evaluate.py results --dataset original
python3 src/models.py
python3 src/error_analysis.py
python3 src/plot_eda.py
python3 src/plot_results.py
```

The model experiments use the original 999-game dataset. Evaluation tables are saved to `outputs/`, extended experiments to `results/`, and figures to `figures/eda/` and `figures/model_results/`. Outputs include per-turn accuracy, cross-validation, learning curves, regularization comparisons, feature importance, feature ablation, and error analysis.

### 3. Reproduce the expanded-data experiments (B, C, D)

```bash
python3 src/evaluate.py results --dataset expanded
python3 src/models_expanded.py
python3 src/models_combat.py
python3 src/pokemon_feature_ablation.py
python3 src/combat_feature_ablation.py
python3 src/training_size_experiment.py
```

The first command produces the 17-feature evaluation tables in `outputs/expanded/`. The other scripts produce the following results in `results/expanded/`:

- `validation_accuracy.csv`
- `combat_validation_accuracy.csv`
- `pokemon_feature_ablation.csv`
- `combat_feature_ablation.csv`
- `training_size_validation.csv`

These experiments compare models and feature sets using validation data.

### 4. Reproduce PCA and clustering

```bash
python3 src/evaluate.py pca --dataset original
python3 src/evaluate.py clusters --dataset original --k 3
python3 src/evaluate.py pca --dataset expanded
python3 src/evaluate.py clusters --dataset expanded --k 3
```

The PCA plots, explained-variance tables, cluster profiles, per-cluster validation metrics, and elbow plots are saved in the corresponding `outputs/` or `outputs/expanded/` directories and their `figures/` subdirectories.

### 5. Reproduce cross-date and confidence analyses

```bash
python3 src/date_generalization.py
python3 src/confidence_analysis.py
python3 src/confidence_feature_analysis.py
```

Run the confidence scripts in this order; the follow-up analysis reads the saved validation predictions from `confidence_analysis.py`. Neither the follow-up analysis nor the earlier confidence experiment evaluates the test set.

- Cross-date results: `results/date_generalization/by_day.csv`, `summary.csv`.
- Confidence results: `results/confidence/validation_predictions.csv`, `confidence_by_turn.csv`, `first_confident_turn.csv`, `first_confident_summary.csv`.
- Follow-up confidence results: `results/confidence/confidence_feature_gaps.csv`, `confidence_by_prize_gap.csv`, `confidence_calibration.csv`.
- All corresponding figures: `figures/model_results/`.

### 6. Reproduce the frozen final model configurations and test results

First reproduce the validation-only check:

```bash
python3 src/final_model_selection.py
```

This verifies the predefined model configurations against expected validation accuracies and writes `results/expanded/final_model_selection_validation.csv`.

The corrected final held-out metrics are already committed as `results/expanded/final_heldout_test.csv`. The script deliberately refuses to overwrite an existing test result. **Only if independently reproducing the published test result, in a disposable copy of the repository**, run:

```bash
# In the disposable copy only; preserve the committed result in the main repository.
mv results/expanded/final_heldout_test.csv results/expanded/final_heldout_test.reference.csv
python3 src/final_model_selection.py --test
```

The test command repeats the validation checks, evaluates the frozen models on the expanded test games after excluding historical overlap, and outputs `results/expanded/final_heldout_test.csv`. Compare it with the reference CSV without changing the model configurations. The test set is not a basis for further model selection.

## Obtaining raw data and reproducing preprocessing (optional)

The original replays are not committed because of their size. Use the bundled processed datasets for exact reproduction of the reported experiments. To obtain raw data independently, create a Kaggle account, configure the [Kaggle CLI](https://github.com/Kaggle/kaggle-api), and authenticate.

```bash
python3 -m pip install kaggle
kaggle auth login
```

The [replay dataset index](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index) links the daily replay datasets. The included downloader retrieves samples from August 18–22, 2026, retains a persistent work directory, and can resume interrupted downloads.

In a separate clean working copy, download and preprocess the **original dataset first**:

```bash
python3 download_balanced_replays_resumable.py \
  --per-day 200 --seed 3345 \
  --work-dir data/raw/original_work \
  --output data/raw/original_replays.zip

python3 src/preprocess.py
```

The original preprocessor recursively reads JSON files under `data/raw/`, so ensure no expanded replays or unrelated JSON files are present when running it. It writes `data/processed/game_states.csv`.

Then download the expanded sample:

```bash
python3 download_balanced_replays_resumable.py \
  --per-day 1000 --seed 3345 \
  --work-dir data/raw/expanded_work \
  --output data/raw/expanded_replays.zip
```

For the enriched features, obtain the English Pokémon card catalog (the English card data CSV, e.g. `EN Card Data.csv`) from the [Pokémon TCG AI Battle Challenge — Strategy competition data](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/data). Accept the data-access terms if required and save the CSV as `data/raw/card_metadata/cards.csv`.

```bash
python3 src/clean_card_metadata.py
python3 src/preprocess_expanded.py
python3 src/add_combat_features.py
```

These scripts produce `card_features_clean.csv`, `game_states_expanded.csv`, and `game_states_combat.csv` under `data/processed/`. An optional combat-data inspection script is available: `python3 src/inspect_pokemon_combat_data.py`.

The downloader commands use the sample sizes and the downloader's default sampling seed. Exact raw replay selection and card-catalog versions must match the original artifacts to regenerate identical processed data. Check the resulting game IDs and feature columns against the committed datasets before using them with the fixed splits. If collecting a new sample instead, it constitutes a new experiment and requires its own split files. The included `src/create_expanded_splits.py` documents expanded split generation; do not run it when reproducing the reported results.

## Team responsibilities

The table lists primary responsibilities and corresponding source files; contributions to the shared pipeline and interpretation are collaborative.

| Team member | Primary responsibilities | Files |
|---|---|---|
| **Yavuz Damkaci** | Kaggle replay retrieval and downloader implementation, original replay preprocessing and game-state feature extraction, cross-date generalization, prediction confidence and follow-up analysis, historical overlap correction, and lead drafting and organization of the project proposal, baseline checkpoint report, final report, and repository documentation | `download_balanced_replays_resumable.py`, `src/preprocess.py`, `src/date_generalization.py`, `src/confidence_analysis.py`, `src/confidence_feature_analysis.py`; overlap correction in `src/final_model_selection.py`; `README.md` (lead documentation) |
| **Dominic Chen** | Model implementation, training and performance comparisons, neural network hyperparameter experiments (hidden units and dropout), cross-validation, training-size experiments, expanded data preprocessing, feature engineering and ablation, feature importance, learning curves and overfitting analysis, error analysis, visualization, and final model selection | `src/models.py`, `src/error_analysis.py`, `src/plot_eda.py`, `src/plot_results.py`, `src/preprocess_expanded.py`, `src/clean_card_metadata.py`, `src/inspect_pokemon_combat_data.py`, `src/add_combat_features.py`, `src/models_expanded.py`, `src/models_combat.py`, `src/pokemon_feature_ablation.py`, `src/combat_feature_ablation.py`, `src/training_size_experiment.py`; `src/final_model_selection.py` (with Yavuz) |
| **Jason Jung** | Game-level splitting, evaluation metrics, checkpoint selection, evaluation tables, PCA, clustering and result reporting | `src/evaluate.py`, `data/processed/game_splits.csv`, `outputs/` and `outputs/expanded/` |
| **Dominic Chen and Jason Jung** | Expanded dataset split and consistency with the evaluation pipeline | `src/create_expanded_splits.py`, `data/processed/game_splits_expanded.csv` |
| **All team members** | Interpretation, integration, reproducibility, documentation, final report and presentation | `README.md`, `requirements.txt`, shared processed datasets and generated results |

## Limitations

- The matches are AI-vs-AI games sampled from five adjacent dates; findings may not generalize to human players, different card pools, or later periods.
- Only information extracted from the current game-state snapshot is modeled. The feature representation does not capture all card effects, deck strategies, hidden information, or sequences of past actions.
- Later turns contain fewer, potentially systematically different games because shorter games have already ended. Changes in performance over turns are therefore not measured on an identical set of games.
- Validation-based model selection and exploratory confidence analysis should be distinguished from final held-out evaluation. The overlap correction reduces historical test contamination, but the earlier expanded test results had already been generated.
- Model confidence is not a guarantee of accuracy and can be miscalibrated. Small subgroups should be interpreted cautiously.

## Sources and Acknowledgments

- [Kaggle Pokémon TCG AI Battle Episodes Index](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index): replay and outcome data.
- [Kaggle Pokémon TCG AI Battle Challenge — Strategy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/data): Pokémon card metadata.
- [PTCGABC engine documentation](https://matsuoinstitute.github.io/cabt/): reference for the game environment and replay interpretation.
- [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), [Matplotlib](https://matplotlib.org/), and [PyTorch](https://pytorch.org/): software libraries used for data processing, modeling, evaluation, and visualization.
