"""
training_size_experiment.py — Does more training data improve winner prediction?

Uses the ORIGINAL 17 features, one shared validation set, and nested,
stratified subsets of the 3,494 expanded-dataset training games.

Run from repository root:
    python3 src/training_size_experiment.py

Output:
    results/expanded/training_size_validation.csv

The test set is NEVER used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

from models import (
    predict_neural_network,
    train_l1_logistic,
    train_logistic,
    train_neural_network,
    train_tree,
)
from models_expanded import load_data


TRAINING_SIZES = [699, 1500, 2500, 3494]
TURNS = [2, 4, 6, 8, 10]
RANDOM_STATE = 42
OUTPUT_PATH = Path("results/expanded/training_size_validation.csv")


def make_nested_training_subsets(df):
    """Select increasingly large, class-balanced subsets of TRAIN games only."""
    train_games = df.loc[
        df["split"] == "train", ["game_id", "p1_wins"]
    ].drop_duplicates()

    if not train_games["game_id"].is_unique:
        raise ValueError("A training game has inconsistent winner labels.")

    total = len(train_games)
    if max(TRAINING_SIZES) != total:
        raise ValueError(
            f"Expected {max(TRAINING_SIZES)} training games; found {total}."
        )

    # Shuffle games within each label once. Taking progressively longer
    # prefixes ensures smaller subsets are contained in larger subsets.
    rng = np.random.default_rng(RANDOM_STATE)
    games_by_label = {
        label: rng.permutation(
            train_games.loc[train_games["p1_wins"] == label, "game_id"].to_numpy()
        )
        for label in (0, 1)
    }

    proportion_p1 = len(games_by_label[1]) / total
    subsets = {}
    previous = set()

    for size in TRAINING_SIZES:
        n_p1 = round(size * proportion_p1)
        n_p0 = size - n_p1
        chosen = set(games_by_label[0][:n_p0]) | set(games_by_label[1][:n_p1])

        if len(chosen) != size or not previous.issubset(chosen):
            raise ValueError("Training subsets are not properly nested.")
        subsets[size] = chosen
        previous = chosen

    return subsets


def main():
    df, original_features = load_data()
    subsets = make_nested_training_subsets(df)
    print("Training game subsets:", ", ".join(map(str, TRAINING_SIZES)))
    print("Using the same validation games for every training size.")

    results = []

    for turn in TURNS:
        turn_states = df[df["turn"] == turn]
        validation = turn_states[turn_states["split"] == "validation"]
        y_val = validation["p1_wins"].to_numpy()

        if validation.empty:
            raise ValueError(f"No validation games at turn {turn}.")

        for size, selected_game_ids in subsets.items():
            train = turn_states[
                (turn_states["split"] == "train")
                & (turn_states["game_id"].isin(selected_game_ids))
            ]

            if train.empty or train["p1_wins"].nunique() != 2:
                raise ValueError(f"Not enough training data for turn={turn}, size={size}.")

            # Match Experiment B's processing: use original features only.
            # Fit the imputer on this training subset, never validation.
            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(train[original_features])
            X_val = imputer.transform(validation[original_features])
            y_train = train["p1_wins"].to_numpy()

            trained_models = {
                "l2_logistic": train_logistic(X_train, y_train),
                "l1_logistic": train_l1_logistic(X_train, y_train),
                "decision_tree": train_tree(X_train, y_train),
            }

            for model_name, model in trained_models.items():
                predictions = model.predict(X_val)
                results.append({
                    "turn": turn,
                    "training_pool_size": size,
                    "train_games_at_turn": len(train),
                    "validation_games": len(validation),
                    "model": model_name,
                    "validation_accuracy": accuracy_score(y_val, predictions),
                })

            network, scaler, _ = train_neural_network(
                X_train, y_train, hidden_units=16, dropout=0.0
            )
            predictions = predict_neural_network(network, scaler, X_val)
            results.append({
                "turn": turn,
                "training_pool_size": size,
                "train_games_at_turn": len(train),
                "validation_games": len(validation),
                "model": "neural_network",
                "validation_accuracy": accuracy_score(y_val, predictions),
            })

        print(f"Finished turn {turn} (validation games: {len(validation)})")

    output = pd.DataFrame(results)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print("\nValidation accuracy by training pool size:")
    comparison = output.pivot(
        index=["turn", "model"],
        columns="training_pool_size",
        values="validation_accuracy",
    )
    print(comparison.round(3).to_string())
    print(f"\nSaved to: {OUTPUT_PATH}")
    print("The test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
