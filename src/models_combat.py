"""Compare original, Pokemon metadata, and combat features on fixed validation games.

Experiment B: 17 original game-state features.
Experiment C: 17 original + 8 Pokemon metadata features.
Experiment D: 17 original + 8 Pokemon metadata + 6 combat features.

Uses the existing expanded game-level splits (train/validation only).
Keeps the test set untouched, and does not overwrite earlier model results.

Run from repository root:
    python3 src/models_combat.py

Output:
    results/expanded/combat_validation_accuracy.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

from add_combat_features import FEATURES as COMBAT_FEATURES
from models import (
    predict_neural_network,
    train_l1_logistic,
    train_logistic,
    train_neural_network,
    train_tree,
)
from models_expanded import NONFEATURE_COLUMNS, POKEMON_FEATURES


COMBAT_DATA = Path("data/processed/game_states_combat.csv")
EXPANDED_SPLITS = Path("data/processed/game_splits_expanded.csv")
ORIGINAL_DATA = Path("data/processed/game_states.csv")
OUTPUT_PATH = Path("results/expanded/combat_validation_accuracy.csv")
TURNS = [2, 4, 6, 8, 10]


def load_combat_data():
    original_columns = pd.read_csv(ORIGINAL_DATA, nrows=0).columns
    original_features = [
        col for col in original_columns if col not in NONFEATURE_COLUMNS
    ]
    if len(original_features) != 17:
        raise ValueError(
            f"Expected 17 original features; found {len(original_features)}"
        )
    if len(POKEMON_FEATURES) != 8 or len(COMBAT_FEATURES) != 6:
        raise ValueError("Expected 8 Pokemon features and 6 combat features")

    data = pd.read_csv(COMBAT_DATA)
    splits = pd.read_csv(EXPANDED_SPLITS)

    if not splits["game_id"].is_unique:
        raise ValueError("Each game must have exactly one split assignment")
    if set(data["game_id"]) != set(splits["game_id"]):
        raise ValueError("Game IDs in combat data and split assignments differ")
    if data.duplicated(["game_id", "turn"]).any():
        raise ValueError("Combat data has duplicate game/turn snapshots")

    needed = original_features + POKEMON_FEATURES + COMBAT_FEATURES
    if len(set(needed)) != 31:
        raise ValueError("Expected 31 distinct model features")
    missing = sorted(set(needed) - set(data.columns))
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    # Explicit left join ensures no snapshot can lose its split assignment.
    df = data.merge(
        splits[["game_id", "split"]],
        on="game_id",
        how="left",
        validate="many_to_one",
    )
    if df["split"].isna().any():
        raise ValueError("Some snapshots have no split assignment")
    if set(df["split"]) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split names or missing split")

    sets = {
        "B_original_17": original_features,
        "C_pokemon_enriched": original_features + POKEMON_FEATURES,
        "D_combat_enriched": needed,
    }
    print(f"Loaded {df['game_id'].nunique()} games and {len(df)} snapshots")
    print("Feature counts: B=17, C=25, D=31")
    return df, sets


def evaluate_feature_set(train, validation, features):
    # Fit preprocessing only on TRAINING examples; never on validation/test.
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    X_train = imputer.fit_transform(train[features])
    X_val = imputer.transform(validation[features])

    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Nonfinite features remain after imputation")

    y_train = train["p1_wins"].to_numpy()
    y_val = validation["p1_wins"].to_numpy()

    scores = {}
    estimators = {
        "l2_logistic": train_logistic(X_train, y_train),
        "l1_logistic": train_l1_logistic(X_train, y_train),
        "decision_tree": train_tree(X_train, y_train),
    }
    for name, model in estimators.items():
        scores[name] = accuracy_score(y_val, model.predict(X_val))

    nn_model, nn_scaler, _ = train_neural_network(
        X_train, y_train, hidden_units=16, dropout=0.0
    )
    scores["neural_network"] = accuracy_score(
        y_val, predict_neural_network(nn_model, nn_scaler, X_val)
    )
    return scores


def main():
    df, feature_sets = load_combat_data()
    results = []
    for turn in TURNS:
        states = df[df["turn"] == turn]
        train = states[states["split"] == "train"]
        validation = states[states["split"] == "validation"]
        if train.empty or validation.empty or train["p1_wins"].nunique() < 2:
            raise ValueError(f"Insufficient training/validation examples at turn {turn}")

        for experiment, features in feature_sets.items():
            scores = evaluate_feature_set(train, validation, features)
            for model, score in scores.items():
                results.append({
                    "experiment": experiment,
                    "turn": turn,
                    "model": model,
                    "train_games": len(train),
                    "validation_games": len(validation),
                    "feature_count": len(features),
                    "validation_accuracy": score,
                })
        print(
            f"Finished turn {turn}: {len(train)} training games, "
            f"{len(validation)} validation games"
        )

    results_df = pd.DataFrame(results)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    table = results_df.pivot(
        index=["turn", "model"],
        columns="experiment",
        values="validation_accuracy",
    )
    table["D_minus_C_pp"] = (
        table["D_combat_enriched"] - table["C_pokemon_enriched"]
    ) * 100

    print("\nValidation accuracy: B vs C vs D (D-C in percentage points)")
    print(table.round(3).to_string())
    print(f"\nSaved to: {OUTPUT_PATH}")
    print("The test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
