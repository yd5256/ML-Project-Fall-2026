"""
confidence_analysis.py — Prediction confidence over time.
Owner: Yavuz

This experiment asks:
    How early can the model make predictions that are confident and reliable?

At each selected turn, the script trains the project's usual L2 logistic
regression on training games and evaluates it on validation games. It measures:
  - overall validation accuracy
  - how many predictions reach different confidence thresholds
  - accuracy among those confident predictions
  - the first analyzed turn when each game reaches a confidence threshold

The test split is never used.

Run from the repository root:
    python3 src/confidence_analysis.py

Outputs are saved in results/confidence/ and figures/model_results/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import train_logistic


# Files from Dom's expanded-data branch.
EXPANDED_DATA = Path("data/processed/game_states_expanded.csv")
EXPANDED_SPLITS = Path("data/processed/game_splits_expanded.csv")
ORIGINAL_DATA = Path("data/processed/game_states.csv")

RESULTS_DIR = Path("results/confidence")
FIGURES_DIR = Path("figures/model_results")

# Even turns with reasonably large validation samples in the expanded dataset.
TURNS = [2, 4, 6, 8, 10, 12, 14]

# We save results for several thresholds, but use 80% for the main figures.
THRESHOLDS = [0.60, 0.70, 0.80, 0.90]
FOCUS_THRESHOLD = 0.80

NONFEATURE_COLUMNS = {"game_id", "source_date", "turn", "p1_wins", "split"}


def load_data():
    """Load expanded data and recover the project's original 17 features."""
    for path in [EXPANDED_DATA, EXPANDED_SPLITS, ORIGINAL_DATA]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run this after switching to or merging "
                "the expanded-data branch."
            )

    # Use the original dataset columns to identify the original 17 features.
    original_columns = pd.read_csv(ORIGINAL_DATA, nrows=0).columns
    features = [
        column
        for column in original_columns
        if column not in NONFEATURE_COLUMNS
    ]

    if len(features) != 17:
        raise ValueError(f"Expected 17 original features, found {len(features)}.")

    states = pd.read_csv(EXPANDED_DATA)
    splits = pd.read_csv(EXPANDED_SPLITS)

    if not splits["game_id"].is_unique:
        raise ValueError("Each game must have exactly one split assignment.")

    df = states.merge(splits, on="game_id", validate="many_to_one")

    if df.duplicated(["game_id", "turn"]).any():
        raise ValueError("Duplicate game/turn snapshots were found.")

    print(
        f"Loaded {df['game_id'].nunique()} games and {len(df)} snapshots."
    )
    print("Using validation data only. The test split is untouched.\n")

    return df, features


def get_predictions_for_turn(df, features, turn):
    """Train logistic regression at one turn and return validation predictions."""
    turn_data = df[df["turn"] == turn]
    train = turn_data[turn_data["split"] == "train"]
    validation = turn_data[turn_data["split"] == "validation"].copy()

    if train.empty or validation.empty:
        return None

    X_train = train[features]
    y_train = train["p1_wins"]
    X_val = validation[features]

    # Reuse the same L2 logistic-regression implementation as models.py.
    model = train_logistic(X_train, y_train)

    # Probability that Player 1 eventually wins.
    p1_probability = model.predict_proba(X_val)[:, 1]
    prediction = (p1_probability >= 0.5).astype(int)

    # Confidence is the probability assigned to whichever player was predicted.
    # Examples:
    #   P1 win probability = 0.82 -> predict P1, confidence = 0.82
    #   P1 win probability = 0.18 -> predict P2, confidence = 0.82
    confidence = np.maximum(p1_probability, 1 - p1_probability)

    result = validation[["game_id", "source_date", "turn", "p1_wins"]].copy()
    result["p1_win_probability"] = p1_probability
    result["predicted_p1_wins"] = prediction
    result["confidence"] = confidence
    result["correct"] = (prediction == validation["p1_wins"]).astype(int)

    return result


def summarize_confidence(predictions):
    """Calculate accuracy and coverage at each turn/confidence threshold."""
    rows = []

    for turn in TURNS:
        turn_predictions = predictions[predictions["turn"] == turn]
        if turn_predictions.empty:
            continue

        total_games = len(turn_predictions)
        overall_accuracy = turn_predictions["correct"].mean()

        for threshold in THRESHOLDS:
            confident = turn_predictions[
                turn_predictions["confidence"] >= threshold
            ]

            rows.append({
                "turn": turn,
                "threshold": threshold,
                "validation_games": total_games,
                "overall_accuracy": overall_accuracy,
                "confident_games": len(confident),
                "coverage": len(confident) / total_games,
                "confident_accuracy": (
                    confident["correct"].mean()
                    if len(confident) > 0
                    else np.nan
                ),
            })

    return pd.DataFrame(rows)


def find_first_confident_turn(predictions):
    """Find when each validation game first reaches each confidence threshold."""
    predictions = predictions.sort_values(["game_id", "turn"])

    # Use games present at turn 2 as the reference validation group.
    reference_games = set(
        predictions[predictions["turn"] == TURNS[0]]["game_id"]
    )

    first_rows = []
    summary_rows = []

    for threshold in THRESHOLDS:
        confident = predictions[predictions["confidence"] >= threshold]

        first = (
            confident
            .sort_values(["game_id", "turn"])
            .drop_duplicates("game_id", keep="first")
        )
        first = first[first["game_id"].isin(reference_games)].copy()
        first["threshold"] = threshold
        first = first.rename(columns={"turn": "first_confident_turn"})

        first_rows.append(first)

        summary_rows.append({
            "threshold": threshold,
            "reference_validation_games": len(reference_games),
            "games_ever_confident": len(first),
            "fraction_ever_confident": len(first) / len(reference_games),
            "median_first_confident_turn": (
                first["first_confident_turn"].median()
                if len(first) > 0
                else np.nan
            ),
            "accuracy_at_first_confident_turn": (
                first["correct"].mean()
                if len(first) > 0
                else np.nan
            ),
        })

    first_confident = pd.concat(first_rows, ignore_index=True)
    first_summary = pd.DataFrame(summary_rows)

    columns = [
        "game_id",
        "source_date",
        "threshold",
        "first_confident_turn",
        "p1_wins",
        "predicted_p1_wins",
        "p1_win_probability",
        "confidence",
        "correct",
    ]

    return first_confident[columns], first_summary


def make_figures(summary, first_confident):
    """Create three presentation-ready figures using the 80% threshold."""
    focus = summary[np.isclose(summary["threshold"], FOCUS_THRESHOLD)]

    # Figure 1: accuracy for all games vs high-confidence predictions.
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(
        focus["turn"],
        focus["overall_accuracy"] * 100,
        marker="o",
        label="All validation games",
    )
    plt.plot(
        focus["turn"],
        focus["confident_accuracy"] * 100,
        marker="o",
        label="Confidence >= 80%",
    )
    plt.xlabel("Turn")
    plt.ylabel("Accuracy (%)")
    plt.title("Prediction Accuracy Over Time")
    plt.xticks(TURNS)
    plt.ylim(45, 100)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "confidence_accuracy_by_turn.png",
        dpi=200,
    )
    plt.close()

    # Figure 2: how many games are confidently predictable at each turn.
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(
        focus["turn"],
        focus["coverage"] * 100,
        marker="o",
    )
    plt.xlabel("Turn")
    plt.ylabel("Validation games with >= 80% confidence (%)")
    plt.title("Share of Games With >= 80% Model Confidence")
    plt.xticks(TURNS)
    plt.ylim(0, 100)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "confidence_coverage_by_turn.png",
        dpi=200,
    )
    plt.close()

    # Figure 3: first analyzed turn where each game reaches 80% confidence.
    first_80 = first_confident[
        np.isclose(first_confident["threshold"], FOCUS_THRESHOLD)
    ]
    counts = first_80["first_confident_turn"].value_counts().sort_index()

    plt.figure(figsize=(7.5, 4.8))
    plt.bar(counts.index.astype(str), counts.values)
    plt.xlabel("First analyzed turn reaching >= 80% confidence")
    plt.ylabel("Number of validation games")
    plt.title("When Games First Become Highly Confident Predictions")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "first_confident_turn_distribution.png",
        dpi=200,
    )
    plt.close()


def print_main_results(summary, first_summary):
    """Print the main 80% confidence results to the terminal."""
    focus = summary[np.isclose(summary["threshold"], FOCUS_THRESHOLD)].copy()

    focus["overall_accuracy"] = (focus["overall_accuracy"] * 100).round(1)
    focus["coverage"] = (focus["coverage"] * 100).round(1)
    focus["confident_accuracy"] = (
        focus["confident_accuracy"] * 100
    ).round(1)

    print("\nResults using an 80% confidence threshold:")
    print(
        focus[[
            "turn",
            "validation_games",
            "overall_accuracy",
            "confident_games",
            "coverage",
            "confident_accuracy",
        ]].to_string(index=False)
    )

    first_80 = first_summary[
        np.isclose(first_summary["threshold"], FOCUS_THRESHOLD)
    ].iloc[0]

    print("\nFirst-confident-turn result:")
    print(
        f"{first_80['games_ever_confident']:.0f} of "
        f"{first_80['reference_validation_games']:.0f} validation games "
        f"({first_80['fraction_ever_confident'] * 100:.1f}%) reached at "
        f"least 80% confidence by turn {max(TURNS)}."
    )
    print(
        f"Median first confident turn: "
        f"{first_80['median_first_confident_turn']:.0f}"
    )
    print(
        f"Accuracy at the first confident turn: "
        f"{first_80['accuracy_at_first_confident_turn'] * 100:.1f}%"
    )


def main():
    df, features = load_data()

    prediction_frames = []

    for turn in TURNS:
        predictions = get_predictions_for_turn(df, features, turn)
        if predictions is None:
            continue

        prediction_frames.append(predictions)
        print(
            f"Turn {turn}: {len(predictions)} validation games, "
            f"accuracy = {predictions['correct'].mean():.3f}"
        )

    if not prediction_frames:
        raise ValueError("No predictions were generated.")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = summarize_confidence(predictions)
    first_confident, first_summary = find_first_confident_turn(predictions)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False,
    )
    summary.to_csv(
        RESULTS_DIR / "confidence_by_turn.csv",
        index=False,
    )
    first_confident.to_csv(
        RESULTS_DIR / "first_confident_turn.csv",
        index=False,
    )
    first_summary.to_csv(
        RESULTS_DIR / "first_confident_summary.csv",
        index=False,
    )

    make_figures(summary, first_confident)
    print_main_results(summary, first_summary)

    print("\nSaved CSV results in results/confidence/.")
    print("Saved figures in figures/model_results/.")
    print("The test split was NOT used.")
    print(
        "Important: model confidence is based on predicted probability. "
        "It should not be treated as a perfectly calibrated real-world probability."
    )


if __name__ == "__main__":
    main()
