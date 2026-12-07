"""Test which combat-feature groups help Pokémon TCG winner prediction.

Uses the same 4,992-game split, the same four models, and the same
training-only median imputation as src/models_combat.py.

Run from project root:
    python3 src/combat_feature_ablation.py

Writes:
    results/expanded/combat_feature_ablation.csv

Only train/validation games are used. The test set remains untouched.
"""

from pathlib import Path

import pandas as pd

from add_combat_features import FEATURES as COMBAT_FEATURES
from models_combat import evaluate_feature_set, load_combat_data

OUTPUT_PATH = Path("results/expanded/combat_feature_ablation.csv")
TURNS = [4, 8, 10]

# Remove each two-player feature group, one at a time.
REMOVED_GROUPS = {
    "hp_fraction": [
        "p1_active_hp_fraction", "p2_active_hp_fraction",
    ],
    "active_energy_count": [
        "p1_active_energy_count", "p2_active_energy_count",
    ],
    "attack_cost_met": [
        "p1_active_printed_attack_cost_met",
        "p2_active_printed_attack_cost_met",
    ],
    "all_combat": list(COMBAT_FEATURES),  # Comparison against Experiment C.
}


def main():
    df, feature_sets = load_combat_data()
    full_features = feature_sets["D_combat_enriched"]

    # Avoid accidentally ablating a metadata or original feature.
    paired_groups = [
        name for group, names in REMOVED_GROUPS.items()
        if group != "all_combat" for name in names
    ]
    if set(paired_groups) != set(COMBAT_FEATURES) or len(paired_groups) != 6:
        raise ValueError("Feature groups do not match the six combat features")
    if set(REMOVED_GROUPS["all_combat"]) != set(COMBAT_FEATURES):
        raise ValueError("all_combat must remove exactly the six combat features")
    if len(full_features) != 31:
        raise ValueError(f"Expected 31 features for Experiment D; found {len(full_features)}")

    rows = []
    for turn in TURNS:
        states = df.loc[df["turn"] == turn]
        train = states.loc[states["split"] == "train"]
        validation = states.loc[states["split"] == "validation"]
        if train.empty or validation.empty or train["p1_wins"].nunique() < 2:
            raise ValueError(f"Insufficient training/validation data at turn {turn}")

        # Train full D once per turn and keep this reference fixed.
        full_scores = evaluate_feature_set(train, validation, full_features)

        variants = {"none_full_D": full_features}
        for group, removed in REMOVED_GROUPS.items():
            removed_set = set(removed)
            variants[group] = [f for f in full_features if f not in removed_set]

        for group, features in variants.items():
            scores = (full_scores if group == "none_full_D"
                      else evaluate_feature_set(train, validation, features))
            for model, accuracy in scores.items():
                rows.append({
                    "turn": turn,
                    "model": model,
                    "removed_group": group,
                    "features_used": len(features),
                    "train_games": len(train),
                    "validation_games": len(validation),
                    "accuracy": accuracy,
                    "full_D_accuracy": full_scores[model],
                    # Positive: removing group hurts => it helps full D.
                    # Negative: removing group helps => it hurts full D.
                    "accuracy_drop_pp": 100 * (full_scores[model] - accuracy),
                })

        print(f"Finished turn {turn}: {len(train)} training games, "
              f"{len(validation)} validation games")

    results = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    comparison = results.loc[results["removed_group"] != "none_full_D"]
    table = comparison.pivot(index=["turn", "removed_group"],
                             columns="model", values="accuracy_drop_pp")
    print("\nValidation accuracy change when removing a combat feature group (pp):")
    print("Positive = the removed feature group helped the full D model.")
    print("Negative = accuracy improved after removing that group.")
    print(table.round(2).to_string())
    print(f"\nSaved to: {OUTPUT_PATH}")
    print("The test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
