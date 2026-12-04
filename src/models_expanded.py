"""
models_expanded.py — Compare original and Pokémon-enriched features on 4,992 games.

Experiment B: Original 17 features.
Experiment C: Original 17 + 8 Pokémon-specific features, excluding card IDs.

Both use the exact same game-level splits. Only validation results are
computed; the test split is held out for final evaluation.

Run from repository root:
    python3 src/models_expanded.py

Output:
    results/expanded/validation_accuracy.csv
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


EXPANDED_DATA = Path("data/processed/game_states_expanded.csv")
EXPANDED_SPLITS = Path("data/processed/game_splits_expanded.csv")
ORIGINAL_DATA = Path("data/processed/game_states.csv")
OUTPUT_PATH = Path("results/expanded/validation_accuracy.csv")

TURNS = [2, 4, 6, 8, 10]
NONFEATURE_COLUMNS = {"game_id", "source_date", "turn", "p1_wins", "split"}

# Card IDs are lookup keys, not meaningful numerical input features.
POKEMON_FEATURES = [
    "p1_active_max_hp",
    "p2_active_max_hp",
    "p1_active_retreat_cost",
    "p2_active_retreat_cost",
    "p1_active_has_ability",
    "p2_active_has_ability",
    "p1_active_max_fixed_attack_damage",
    "p2_active_max_fixed_attack_damage",
]


def load_data():
    # Use the original dataset's columns as the authoritative list of 17 features.
    original_columns = pd.read_csv(ORIGINAL_DATA, nrows=0).columns
    original_features = [
        col for col in original_columns if col not in NONFEATURE_COLUMNS
    ]
    if len(original_features) != 17:
        raise ValueError(
            f"Expected 17 original features, found {len(original_features)}."
        )

    states = pd.read_csv(EXPANDED_DATA)
    splits = pd.read_csv(EXPANDED_SPLITS)

    if not splits["game_id"].is_unique:
        raise ValueError("Each game must have exactly one split assignment.")

    df = states.merge(
        splits, on="game_id", how="left", validate="many_to_one"
    )
    if df["split"].isna().any():
        raise ValueError("Some game snapshots have no split assignment.")
    if set(splits["game_id"]) != set(states["game_id"]):
        raise ValueError("Split file and expanded dataset have different games.")

    needed = original_features + POKEMON_FEATURES
    missing_columns = [col for col in needed if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing feature columns: {missing_columns}")

    print(f"Loaded {df['game_id'].nunique()} games and {len(df)} snapshots.")
    print(f"Original features: {len(original_features)}")
    print(f"Pokémon features: {len(POKEMON_FEATURES)}")

    return df, original_features


def main():
    df, original_features = load_data()
    feature_sets = {
        "B_original_17": original_features,
        "C_pokemon_enriched": original_features + POKEMON_FEATURES,
    }

    results = []
    for turn in TURNS:
        turn_states = df[df["turn"] == turn]
        train = turn_states[turn_states["split"] == "train"]
        validation = turn_states[turn_states["split"] == "validation"]

        if train.empty or validation.empty or train["p1_wins"].nunique() < 2:
            print(f"Skipping turn {turn}: insufficient train/validation data.")
            continue

        y_train = train["p1_wins"].to_numpy()
        y_val = validation["p1_wins"].to_numpy()

        for experiment, features in feature_sets.items():
            # Fit missing-value imputation on training data only. For C,
            # indicator columns let models distinguish missing damage from
            # truly zero-damage attacks. Validation is only transformed.
            imputer = SimpleImputer(
                strategy="median", add_indicator=(experiment == "C_pokemon_enriched")
            )
            X_train = imputer.fit_transform(train[features])
            X_val = imputer.transform(validation[features])

            # Reuse the same model implementations as the original project.
            estimators = {
                "l2_logistic": train_logistic(X_train, y_train),
                "l1_logistic": train_l1_logistic(X_train, y_train),
                "decision_tree": train_tree(X_train, y_train),
            }

            for model_name, model in estimators.items():
                predictions = model.predict(X_val)
                results.append({
                    "experiment": experiment,
                    "turn": turn,
                    "model": model_name,
                    "train_games": len(train),
                    "validation_games": len(validation),
                    "validation_accuracy": accuracy_score(y_val, predictions),
                })

            network, scaler, _ = train_neural_network(
                X_train, y_train, hidden_units=16, dropout=0.0
            )
            predictions = predict_neural_network(network, scaler, X_val)
            results.append({
                "experiment": experiment,
                "turn": turn,
                "model": "neural_network",
                "train_games": len(train),
                "validation_games": len(validation),
                "validation_accuracy": accuracy_score(y_val, predictions),
            })

        print(f"Finished turn {turn} (validation games: {len(validation)})")

    if not results:
        raise ValueError("No model results were generated.")

    results_df = pd.DataFrame(results)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nValidation accuracy (Experiment B vs C):")
    comparison = results_df.pivot(
        index=["turn", "model"],
        columns="experiment",
        values="validation_accuracy",
    )
    print(comparison.round(3).to_string())
    print(f"\nSaved to: {OUTPUT_PATH}")
    print("The test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
