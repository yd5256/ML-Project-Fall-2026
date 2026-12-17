"""Compare game-state gaps and calibration using saved validation predictions.

Run from the repository root:
    python3 src/confidence_feature_analysis.py

Uses the 17-feature L2 logistic model from confidence_analysis.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data/processed"
RESULTS_DIR = REPO_ROOT / "results/confidence"
FIGURES_DIR = REPO_ROOT / "figures/model_results"

PREDICTIONS_PATH = RESULTS_DIR / "validation_predictions.csv"
STATES_PATH = DATA_DIR / "game_states_expanded.csv"
SPLITS_PATH = DATA_DIR / "game_splits_expanded.csv"

TURNS = [2, 4, 6, 8, 10, 12, 14]
FOCUS_TURNS = [8, 10]
THRESHOLD = 0.80
CONFIDENCE_BINS = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00000001]
CONFIDENCE_LABELS = ["50–<60%", "60–<70%", "70–<80%", "80–<90%", "90–100%"]
PRIZE_GROUPS = ["0", "1", "2", "3+"]

# Absolute differences between the two players.
GAP_FEATURES = {
    "prizes_remaining": "Prize-card gap",
    "total_hp": "Total HP gap",
    "total_energy": "Total Energy gap",
    "pokemon_in_play": "Pokémon-in-play gap",
}


def load_validation_data():
    """Join saved validation predictions to matching game states."""
    predictions = pd.read_csv(PREDICTIONS_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    if not splits["game_id"].is_unique:
        raise ValueError("Duplicate game IDs in splits.")

    validation_ids = set(splits.loc[splits["split"] == "validation", "game_id"])
    if not set(predictions["game_id"]).issubset(validation_ids):
        raise ValueError("Predictions contain non-validation games.")
    if set(predictions["turn"]) != set(TURNS):
        raise ValueError("Unexpected checkpoint turns in predictions.")

    feature_columns = [
        f"p{player}_{feature}" for feature in GAP_FEATURES for player in (1, 2)
    ]
    keys = ["game_id", "turn", "p1_wins", "source_date"]
    states = pd.read_csv(STATES_PATH, usecols=keys + feature_columns)
    states = states[
        states["game_id"].isin(validation_ids) & states["turn"].isin(TURNS)
    ]

    # Check that every validation prediction has exactly one matching snapshot.
    data = predictions.merge(
        states, on=keys, how="outer", validate="one_to_one", indicator=True
    )
    if not data["_merge"].eq("both").all() or data.duplicated(["game_id", "turn"]).any():
        raise ValueError("Predictions and game states do not match.")

    probability = data["p1_win_probability"].to_numpy()
    prediction = (probability >= 0.5).astype(int)
    if (
        not np.isfinite(probability).all()
        or not ((probability >= 0) & (probability <= 1)).all()
        or not np.allclose(data["confidence"], np.maximum(probability, 1 - probability))
        or not np.array_equal(data["predicted_p1_wins"], prediction)
        or not np.array_equal(data["correct"], (prediction == data["p1_wins"]).astype(int))
    ):
        raise ValueError("Inconsistent saved predictions or confidence values.")
    if not np.isfinite(data[feature_columns].to_numpy()).all():
        raise ValueError("Missing or nonfinite game-state features.")

    for feature in GAP_FEATURES:
        data[f"abs_{feature}_gap"] = (
            data[f"p1_{feature}"] - data[f"p2_{feature}"]
        ).abs()

    data["high_confidence"] = data["confidence"] >= THRESHOLD
    data["prize_gap_group"] = pd.cut(
        data["abs_prizes_remaining_gap"], [-1, 0, 1, 2, np.inf], labels=PRIZE_GROUPS
    )
    data["confidence_bin"] = pd.cut(
        data["confidence"], CONFIDENCE_BINS, labels=CONFIDENCE_LABELS, right=False
    )
    if data[["prize_gap_group", "confidence_bin"]].isna().any().any():
        raise ValueError("Snapshot outside analysis bins.")

    return data


def compare_feature_gaps(data):
    """Compare feature gaps by confidence group at each turn."""
    rows = []
    for turn in TURNS:
        at_turn = data[data["turn"] == turn]
        for high in (False, True):
            group = at_turn[at_turn["high_confidence"] == high]
            row = {
                "turn": turn,
                "confidence_group": "high" if high else "low",
                "threshold": THRESHOLD,
                "games": len(group),
                "mean_confidence": group["confidence"].mean(),
                "accuracy": group["correct"].mean(),
            }
            for feature in GAP_FEATURES:
                row[f"mean_abs_{feature}_gap"] = group[
                    f"abs_{feature}_gap"
                ].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_prize_gaps(data):
    """Measure confidence coverage for each absolute Prize-card gap."""
    rows = []
    for turn in TURNS:
        at_turn = data[data["turn"] == turn]
        for gap in PRIZE_GROUPS:
            group = at_turn[at_turn["prize_gap_group"] == gap]
            rows.append({
                "turn": turn,
                "prize_gap": gap,
                "threshold": THRESHOLD,
                "games": len(group),
                "high_confidence_games": int(group["high_confidence"].sum()),
                "high_confidence_coverage": group["high_confidence"].mean(),
                "mean_confidence": group["confidence"].mean(),
                "accuracy": group["correct"].mean(),
            })
    return pd.DataFrame(rows)


def summarize_calibration(data):
    """Compare predicted confidence with observed accuracy in fixed bins."""
    rows = []
    for turn in TURNS:
        at_turn = data[data["turn"] == turn]
        for bin_label in CONFIDENCE_LABELS:
            group = at_turn[at_turn["confidence_bin"] == bin_label]
            mean_confidence = group["confidence"].mean()
            accuracy = group["correct"].mean()
            rows.append({
                "turn": turn,
                "confidence_bin": bin_label,
                "games": len(group),
                "mean_confidence": mean_confidence,
                "observed_accuracy": accuracy,
                "accuracy_minus_confidence_pp": 100 * (accuracy - mean_confidence),
            })
    return pd.DataFrame(rows)


def plot_feature_gaps(comparison):
    """Plot feature gaps by confidence group."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for ax, (feature, title) in zip(axes.flat, GAP_FEATURES.items()):
        for group, label, color in [
            ("low", "Below 80% confidence", "#E18D3D"),
            ("high", "At least 80% confidence", "#2B6CB0"),
        ]:
            subset = comparison[comparison["confidence_group"] == group]
            ax.plot(
                subset["turn"],
                subset[f"mean_abs_{feature}_gap"],
                marker="o",
                label=label,
                color=color,
            )
        ax.set_title(title)
        ax.set_ylabel("Mean absolute gap")
        ax.set_xticks(TURNS)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Turn")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=2, frameon=False)
    fig.suptitle("Board-State Differences by Model Confidence (Validation)")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(FIGURES_DIR / "confidence_feature_gaps.png", dpi=200)
    plt.close(fig)


def plot_prize_gaps(summary):
    """Plot confidence coverage by Prize-card gap."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(PRIZE_GROUPS))
    width = 0.35

    for i, (turn, color) in enumerate(zip(FOCUS_TURNS, ["#2B6CB0", "#E18D3D"])):
        subset = summary[summary["turn"] == turn].set_index("prize_gap").loc[PRIZE_GROUPS]
        heights = subset["high_confidence_coverage"] * 100
        bars = ax.bar(
            x + (i - 0.5) * width, heights, width,
            label=f"Turn {turn}", color=color,
        )
        for bar, count in zip(bars, subset["games"]):
            if count:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.1f}%",
                    (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8,
                )

    ax.set_xlabel("Absolute difference in remaining Prize cards")
    ax.set_ylabel("Games with at least 80% confidence (%)")
    ax.set_title("High-Confidence Coverage by Prize-Card Gap (Validation)")
    ax.set_xticks(x, PRIZE_GROUPS)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confidence_by_prize_gap.png", dpi=200)
    plt.close(fig)


def plot_calibration(calibration):
    """Plot calibration at turns 8 and 10."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([50, 100], [50, 100], "--", color="gray", label="Perfect calibration")
    for turn, color in zip(FOCUS_TURNS, ["#2B6CB0", "#E18D3D"]):
        subset = calibration[
            (calibration["turn"] == turn) & (calibration["games"] > 0)
        ]
        ax.plot(
            subset["mean_confidence"] * 100,
            subset["observed_accuracy"] * 100,
            marker="o", label=f"Turn {turn}", color=color,
        )
        for row in subset.itertuples():
            if row.games < 20:
                # Flag small bins.
                ax.annotate(
                    f"n={row.games}",
                    (row.mean_confidence * 100, row.observed_accuracy * 100),
                    xytext=(4, -10), textcoords="offset points", fontsize=8,
                )
    ax.set_xlabel("Mean model confidence in predicted winner (%)")
    ax.set_ylabel("Observed prediction accuracy (%)")
    ax.set_title("Confidence Calibration on Validation Games")
    ax.set_xlim(50, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confidence_calibration.png", dpi=200)
    plt.close(fig)


def main():
    data = load_validation_data()
    comparison = compare_feature_gaps(data)
    prize_summary = summarize_prize_gaps(data)
    calibration = summarize_calibration(data)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(RESULTS_DIR / "confidence_feature_gaps.csv", index=False)
    prize_summary.to_csv(RESULTS_DIR / "confidence_by_prize_gap.csv", index=False)
    calibration.to_csv(RESULTS_DIR / "confidence_calibration.csv", index=False)

    plot_feature_gaps(comparison)
    plot_prize_gaps(prize_summary)
    plot_calibration(calibration)

    print(f"Loaded {data['game_id'].nunique()} validation games and {len(data)} checkpoint predictions.")
    print(f"High confidence threshold: {THRESHOLD:.0%}")
    for title, table in [
        ("Feature comparisons", comparison),
        ("Prize-gap breakdown", prize_summary),
        ("Calibration", calibration),
    ]:
        print(f"\n{title} at turns 8 and 10:")
        print(table[table["turn"].isin(FOCUS_TURNS)].round(3).to_string(index=False))
    print("\nSaved three CSVs in results/confidence/ and three PNGs in figures/model_results/.")


if __name__ == "__main__":
    main()
