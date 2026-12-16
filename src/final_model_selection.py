"""Freeze per-turn model choices using validation data, then evaluate test once.

Run from the repository root:
    python3 src/final_model_selection.py              # validation only
    python3 src/final_model_selection.py --test       # final held-out test

Never uses test data for model/feature selection, fitting, or imputation.
Depends on src/models.py, src/models_combat.py, and existing processed data.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from models import (
    prize_baseline,
    predict_neural_network,
    train_l1_logistic,
    train_neural_network,
    train_tree,
)
from models_combat import load_combat_data


OUTPUT_DIR = Path("results/expanded")
VALIDATION_PATH = OUTPUT_DIR / "final_model_selection_validation.csv"
TEST_PATH = OUTPUT_DIR / "final_heldout_test.csv"

# Fixed before seeing any test outcomes, based on the existing validation runs.
# Third entry is an approximate expected validation accuracy for auditing.
FINAL_CHOICES = {
    2: ("B_original_17", "decision_tree", 0.538),
    4: ("C_without_ability", "neural_network", 0.611),
    6: ("B_original_17", "neural_network", 0.653),
    8: ("C_without_ability", "neural_network", 0.731),
    10: ("C_without_fixed_damage", "l1_logistic", 0.754),
}


def build_feature_sets(original_sets):
    base = original_sets["B_original_17"]
    enriched = original_sets["C_pokemon_enriched"]
    ability = {"p1_active_has_ability", "p2_active_has_ability"}
    damage = {
        "p1_active_max_fixed_attack_damage",
        "p2_active_max_fixed_attack_damage",
    }
    if not ability.issubset(enriched) or not damage.issubset(enriched):
        raise ValueError("Expected Pokemon metadata columns were not found")
    return {
        "B_original_17": base,
        "C_without_ability": [col for col in enriched if col not in ability],
        "C_without_fixed_damage": [col for col in enriched if col not in damage],
    }


def fit_one(train, features, model_name):
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    X_train = imputer.fit_transform(train[features])
    if not np.isfinite(X_train).all():
        raise ValueError("Nonfinite training features remain after imputation")
    y_train = train["p1_wins"].to_numpy()

    if model_name == "decision_tree":
        model = train_tree(X_train, y_train)
        scaler = None
    elif model_name == "l1_logistic":
        model = train_l1_logistic(X_train, y_train)
        scaler = None
    elif model_name == "neural_network":
        model, scaler, _ = train_neural_network(
            X_train, y_train, hidden_units=16, dropout=0.0
        )
    else:
        raise ValueError(f"Unrecognized model: {model_name}")
    return imputer, model, scaler


def predict_one(data, features, model_name, trained):
    imputer, model, scaler = trained
    X = imputer.transform(data[features])
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite prediction features remain after imputation")
    if model_name == "neural_network":
        return predict_neural_network(model, scaler, X)
    return model.predict(X)


def score(data, predictions):
    y = data["p1_wins"].to_numpy()
    return {
        "games": len(data),
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "macro_f1": f1_score(y, predictions, average="macro", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test", action="store_true",
        help="Evaluate frozen selections on the untouched test split once",
    )
    args = parser.parse_args()

    if args.test and TEST_PATH.exists():
        raise FileExistsError(
            f"{TEST_PATH} already exists. Do not rerun model selection "
            "against test results."
        )
    if args.test and not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"First run the validation-only check to create {VALIDATION_PATH}"
        )

    df, original_sets = load_combat_data()
    feature_sets = build_feature_sets(original_sets)
    validation_rows = []
    trained_models = {}

    for turn, (feature_set, model_name, expected_val) in FINAL_CHOICES.items():
        states = df[df["turn"] == turn]
        train = states[states["split"] == "train"]
        val = states[states["split"] == "validation"]
        if train.empty or val.empty or train["p1_wins"].nunique() < 2:
            raise ValueError(f"Insufficient training/validation examples at turn {turn}")
        if not train["game_id"].is_unique or not val["game_id"].is_unique:
            raise ValueError(f"Duplicated game IDs at turn {turn}")

        features = feature_sets[feature_set]
        fitted = fit_one(train, features, model_name)
        val_predictions = predict_one(val, features, model_name, fitted)
        val_scores = score(val, val_predictions)
        val_accuracy = val_scores["accuracy"]
        if abs(val_accuracy - expected_val) > 0.012:
            raise ValueError(
                f"Turn {turn} validation accuracy {val_accuracy:.3%} "
                f"does not match previous result (~{expected_val:.3%}). "
                "Check the feature set and preprocessing before testing."
            )

        validation_rows.append({
            "turn": turn,
            "feature_set": feature_set,
            "model": model_name,
            "feature_columns": len(features),
            "train_games": len(train),
            "validation_games": len(val),
            "validation_accuracy": val_accuracy,
        })
        trained_models[turn] = (features, model_name, fitted)
        print(
            f"Turn {turn}: {feature_set}, {model_name} -> "
            f"validation accuracy {val_accuracy:.3%} ({len(val)} games)"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.DataFrame(validation_rows)

    if not args.test:
        val_df.to_csv(VALIDATION_PATH, index=False)
        print(f"\nFrozen validation selections saved to {VALIDATION_PATH}")
        print("Test set has NOT been evaluated. Commit this selection before final testing.")
        return

    # Check that selected configurations were recorded before final test evaluation.
    recorded = pd.read_csv(VALIDATION_PATH)
    for row in validation_rows:
        old = recorded[recorded["turn"] == row["turn"]]
        if len(old) != 1 or any(
            old.iloc[0][key] != row[key]
            for key in ("feature_set", "model", "feature_columns")
        ):
            raise ValueError("Saved validation selection changed. Do not access test.")

    # Exclude games that appeared in the original dataset.
    original_splits = pd.read_csv(
        "data/processed/game_splits.csv"
    )
    original_ids = set(original_splits["game_id"])

    test_df = df[df["split"] == "test"].copy()

    overlap = test_df["game_id"].isin(original_ids)
    clean_test_df = test_df.loc[~overlap].copy()

    print(f"\nOriginal test games: {test_df['game_id'].nunique()}")
    print(f"Excluded games: {test_df.loc[overlap, 'game_id'].nunique()}")
    print(f"Clean test games: {clean_test_df['game_id'].nunique()}")

    assert set(clean_test_df["game_id"]).isdisjoint(original_ids)

    test_rows = []
    for turn, (features, model_name, fitted) in trained_models.items():
        test = clean_test_df[clean_test_df["turn"] == turn]
        if test.empty or not test["game_id"].is_unique:
            raise ValueError(f"Invalid test examples at turn {turn}")
        predictions = predict_one(test, features, model_name, fitted)
        metrics = score(test, predictions)

        baseline_predictions = prize_baseline(
            test["p1_prizes_remaining"],
            test["p2_prizes_remaining"],
        )

        baseline_accuracy = accuracy_score(
            test["p1_wins"], baseline_predictions
        )

        metrics["prize_baseline_accuracy"] = baseline_accuracy
        metrics["improvement_pp"] = (
            metrics["accuracy"] - baseline_accuracy
        ) * 100
        
        test_rows.append({
            "turn": turn,
            "feature_set": FINAL_CHOICES[turn][0],
            "model": model_name,
            "feature_columns": len(features),
            **metrics,
        })
        print(
            f"TEST turn {turn}: {metrics['accuracy']:.3%} accuracy, "
            f"{metrics['macro_f1']:.3f} macro-F1, {len(test)} games"
        )

    pd.DataFrame(test_rows).to_csv(TEST_PATH, index=False)
    print(f"\nFinal held-out test results saved to {TEST_PATH}")
    print("Do not use these results to choose new models or features.")


if __name__ == "__main__":
    main()
