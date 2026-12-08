"""Pokémon feature-group ablation for the expanded Pokémon TCG dataset.

Start with all 17 original + 8 Pokémon features (Experiment C), then
remove one Pokémon feature group at a time. Include removing all Pokémon
features as a reference to Experiment B.

Uses the same game-level training/validation split as models_expanded.py.
Does not evaluate the test set or overwrite existing experiment outputs.

Run from the repository root:
    python3 src/pokemon_feature_ablation.py

Output:
    results/expanded/pokemon_feature_ablation.csv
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
from models_expanded import POKEMON_FEATURES, load_data


OUTPUT_PATH = Path("results/expanded/pokemon_feature_ablation.csv")
TURNS = [4, 8, 10]

# Group each feature with the equivalent feature for the other player.
FEATURE_GROUPS = {
    "max_hp": ["p1_active_max_hp", "p2_active_max_hp"],
    "retreat_cost": ["p1_active_retreat_cost", "p2_active_retreat_cost"],
    "has_ability": ["p1_active_has_ability", "p2_active_has_ability"],
    "fixed_attack_damage": [
        "p1_active_max_fixed_attack_damage",
        "p2_active_max_fixed_attack_damage",
    ],
    "all_pokemon": POKEMON_FEATURES,
}


def evaluate_models(train, validation, features):
    """Train all four original models; return validation accuracy by model.

    Median imputation and missingness indicators are learned only from
    training examples. All training variants have the same game IDs.
    """
    y_train = train["p1_wins"].to_numpy()
    y_val = validation["p1_wins"].to_numpy()

    imputer = SimpleImputer(strategy="median", add_indicator=True)
    X_train = imputer.fit_transform(train[features])
    X_val = imputer.transform(validation[features])

    # All candidate feature sets should have usable numerical inputs.
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Nonfinite values remain after imputation.")

    trained = {
        "l2_logistic": train_logistic(X_train, y_train),
        "l1_logistic": train_l1_logistic(X_train, y_train),
        "decision_tree": train_tree(X_train, y_train),
    }
    scores = {
        name: accuracy_score(y_val, model.predict(X_val))
        for name, model in trained.items()
    }

    network, scaler, _ = train_neural_network(
        X_train, y_train, hidden_units=16, dropout=0.0
    )
    scores["neural_network"] = accuracy_score(
        y_val, predict_neural_network(network, scaler, X_val)
    )
    return scores


def main():
    df, original_features = load_data()

    if set(FEATURE_GROUPS["all_pokemon"]) != set(POKEMON_FEATURES):
        raise ValueError("All Pokémon features must be included in the groups.")

    full_features = original_features + POKEMON_FEATURES
    rows = []

    for turn in TURNS:
        turn_data = df[df["turn"] == turn]
        train = turn_data[turn_data["split"] == "train"]
        validation = turn_data[turn_data["split"] == "validation"]

        if train.empty or validation.empty or train["p1_wins"].nunique() < 2:
            raise ValueError(f"Not enough training/validation data at turn {turn}.")

        # Full C model, trained once per turn; all comparisons share it.
        full_scores = evaluate_models(train, validation, full_features)
        for model, score in full_scores.items():
            rows.append({
                "turn": turn,
                "model": model,
                "removed_group": "none_full_C",
                "features_used": len(full_features),
                "train_games": len(train),
                "validation_games": len(validation),
                "accuracy": score,
                "full_C_accuracy": score,
                "accuracy_drop_pp": 0.0,
            })

        for group_name, removed in FEATURE_GROUPS.items():
            remaining = [f for f in full_features if f not in removed]
            scores = evaluate_models(train, validation, remaining)

            for model, score in scores.items():
                # Positive => removing the group hurts, so the group helps.
                # Negative => removing the group improves validation accuracy.
                rows.append({
                    "turn": turn,
                    "model": model,
                    "removed_group": group_name,
                    "features_used": len(remaining),
                    "train_games": len(train),
                    "validation_games": len(validation),
                    "accuracy": score,
                    "full_C_accuracy": full_scores[model],
                    "accuracy_drop_pp": 100 * (full_scores[model] - score),
                })

        print(
            f"Finished turn {turn}: {len(train)} training games, "
            f"{len(validation)} validation games"
        )

    results = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    # Focus the terminal output on the value of each feature group.
    comparison = results[results["removed_group"] != "none_full_C"].copy()
    comparison["accuracy_drop_pp"] = comparison["accuracy_drop_pp"].round(2)
    print("\nValidation accuracy change when removing a feature group (percentage points):")
    print("Positive = group helps; negative = removing group improves accuracy.")
    print(
        comparison.pivot(
            index=["turn", "removed_group"],
            columns="model",
            values="accuracy_drop_pp",
        ).round(2).to_string()
    )
    print(f"\nSaved to: {OUTPUT_PATH}")
    print("The test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
