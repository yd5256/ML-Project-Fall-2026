"""
date_generalization.py — Cross-day generalization analysis for Pokémon TCG winner prediction.
Owner: Yavuz

Question:
    Does the logistic-regression model learn game-state relationships that generalize
    across different Kaggle collection days, or does performance depend strongly on
    the particular day used for evaluation?

Method:
    - Use ONLY games assigned to the project's training split.
    - At each selected turn, hold out one source_date at a time.
    - Train L2 logistic regression on the other source dates.
    - Evaluate on the held-out date.
    - Repeat for every source date.

This is a robustness/generalization experiment, not the final test evaluation.
The validation and test splits are not used.

Run from the repository root:
    python3 src/date_generalization.py

Optional custom turns:
    python3 src/date_generalization.py --turns 4 6 8 10 12 14

Outputs:
    results/date_generalization/by_day.csv
    results/date_generalization/summary.csv
    figures/model_results/date_generalization_by_turn.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from models import train_logistic  # noqa: E402


EXPANDED_DATA = REPO_ROOT / "data/processed/game_states_expanded.csv"
EXPANDED_SPLITS = REPO_ROOT / "data/processed/game_splits_expanded.csv"
ORIGINAL_DATA = REPO_ROOT / "data/processed/game_states.csv"

RESULTS_DIR = REPO_ROOT / "results/date_generalization"
FIGURES_DIR = REPO_ROOT / "figures/model_results"

DEFAULT_TURNS = [4, 8, 10, 12]
NONFEATURE_COLUMNS = {"game_id", "source_date", "turn", "p1_wins", "split"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure cross-day generalization using leave-one-source-date-out evaluation."
    )
    parser.add_argument(
        "--turns",
        nargs="+",
        type=int,
        default=DEFAULT_TURNS,
        help=f"Turns to evaluate (default: {DEFAULT_TURNS}).",
    )
    return parser.parse_args()


def load_data():
    """Load the expanded states and split assignments and identify original features."""
    if not EXPANDED_DATA.exists():
        raise FileNotFoundError(f"Missing expanded data file: {EXPANDED_DATA}")
    if not EXPANDED_SPLITS.exists():
        raise FileNotFoundError(f"Missing expanded split file: {EXPANDED_SPLITS}")
    if not ORIGINAL_DATA.exists():
        raise FileNotFoundError(f"Missing original data file: {ORIGINAL_DATA}")

    # Match Dom's expanded experiment: the original dataset defines the 17
    # baseline features. This intentionally excludes the newer Pokémon card
    # metadata so the experiment tests generalization of the established model.
    original_columns = pd.read_csv(ORIGINAL_DATA, nrows=0).columns
    features = [
        col for col in original_columns if col not in NONFEATURE_COLUMNS
    ]

    if len(features) != 17:
        raise ValueError(f"Expected 17 original features, found {len(features)}.")

    states = pd.read_csv(EXPANDED_DATA)
    splits = pd.read_csv(EXPANDED_SPLITS)

    if not splits["game_id"].is_unique:
        raise ValueError("Each game must have exactly one split assignment.")

    df = states.merge(
        splits,
        on="game_id",
        how="left",
        validate="many_to_one",
    )

    if df["split"].isna().any():
        raise ValueError("Some game snapshots have no split assignment.")

    if set(states["game_id"]) != set(splits["game_id"]):
        raise ValueError("Expanded dataset and split file contain different game IDs.")

    required = set(features) | {
        "game_id",
        "source_date",
        "turn",
        "p1_wins",
        "split",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Use only the training split. Validation and test remain untouched.
    train_df = df[df["split"] == "train"].copy()

    if train_df.empty:
        raise ValueError("No training games were found.")

    dates = sorted(train_df["source_date"].dropna().astype(str).unique())
    if len(dates) < 2:
        raise ValueError("Need at least two source dates for cross-day analysis.")

    print(
        f"Loaded {df['game_id'].nunique()} games and {len(df)} snapshots "
        f"from the expanded dataset."
    )
    print(
        f"Using only the {train_df['game_id'].nunique()} games in the training split."
    )
    print("Validation and test splits are untouched.")
    print(f"Source dates: {', '.join(dates)}")
    print(f"Features: {len(features)} original game-state features.\n")

    return train_df, features, dates


def evaluate_leave_one_day_out(train_df, features, dates, turns):
    """Train on all but one date and evaluate on the held-out date."""
    rows = []

    for turn in turns:
        at_turn = train_df[train_df["turn"] == turn]

        if at_turn.empty:
            print(f"Turn {turn}: no training games reached this turn; skipping.")
            continue

        print(f"Turn {turn}:")

        for heldout_date in dates:
            fit = at_turn[at_turn["source_date"].astype(str) != heldout_date]
            heldout = at_turn[at_turn["source_date"].astype(str) == heldout_date]

            if fit.empty or heldout.empty:
                print(f"  {heldout_date}: missing fit or held-out data; skipping.")
                continue

            if fit["p1_wins"].nunique() < 2:
                print(f"  {heldout_date}: training data has only one class; skipping.")
                continue

            X_fit = fit[features]
            y_fit = fit["p1_wins"]
            X_heldout = heldout[features]
            y_heldout = heldout["p1_wins"]

            model = train_logistic(X_fit, y_fit)
            predictions = model.predict(X_heldout)
            accuracy = accuracy_score(y_heldout, predictions)

            rows.append(
                {
                    "turn": turn,
                    "heldout_date": heldout_date,
                    "train_games": len(fit),
                    "heldout_games": len(heldout),
                    "heldout_p1_win_rate": y_heldout.mean(),
                    "accuracy": accuracy,
                    "correct_predictions": int((predictions == y_heldout.to_numpy()).sum()),
                }
            )

            print(
                f"  hold out {heldout_date}: "
                f"n={len(heldout):4d}, accuracy={accuracy:.3f}"
            )

        print()

    if not rows:
        raise ValueError("No cross-day results were generated.")

    return pd.DataFrame(rows)


def build_summary(by_day):
    """Summarize performance across held-out dates for each turn."""
    summary_rows = []

    for turn, group in by_day.groupby("turn", sort=True):
        total_games = int(group["heldout_games"].sum())
        total_correct = int(group["correct_predictions"].sum())

        summary_rows.append(
            {
                "turn": int(turn),
                "dates_evaluated": len(group),
                "total_heldout_games": total_games,
                "mean_accuracy": group["accuracy"].mean(),
                "std_accuracy": group["accuracy"].std(ddof=0),
                "min_accuracy": group["accuracy"].min(),
                "max_accuracy": group["accuracy"].max(),
                "range_accuracy": group["accuracy"].max() - group["accuracy"].min(),
                "pooled_accuracy": total_correct / total_games,
            }
        )

    return pd.DataFrame(summary_rows).sort_values("turn").reset_index(drop=True)


def make_figure(by_day, summary):
    """Plot held-out-date accuracy across turns, plus the mean line."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    for heldout_date, group in by_day.groupby("heldout_date", sort=True):
        group = group.sort_values("turn")
        ax.plot(
            group["turn"],
            100 * group["accuracy"],
            marker="o",
            linewidth=1.5,
            label=str(heldout_date),
        )

    ax.plot(
        summary["turn"],
        100 * summary["mean_accuracy"],
        marker="o",
        linewidth=3,
        linestyle="--",
        label="Mean across held-out dates",
    )

    ax.axhline(50, linestyle=":", linewidth=1, label="Chance (50%)")
    ax.set_xlabel("Turn")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cross-Day Generalization of Logistic Regression")
    ax.set_xticks(sorted(by_day["turn"].unique()))
    ax.set_ylim(40, 100)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()

    output_path = FIGURES_DIR / "date_generalization_by_turn.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path


def print_summary(summary):
    """Print a presentation-friendly summary table."""
    display = summary.copy()

    for col in [
        "mean_accuracy",
        "std_accuracy",
        "min_accuracy",
        "max_accuracy",
        "range_accuracy",
        "pooled_accuracy",
    ]:
        display[col] = (100 * display[col]).round(1)

    display = display.rename(
        columns={
            "mean_accuracy": "mean_accuracy_pct",
            "std_accuracy": "std_pct",
            "min_accuracy": "min_pct",
            "max_accuracy": "max_pct",
            "range_accuracy": "range_pct",
            "pooled_accuracy": "pooled_accuracy_pct",
        }
    )

    print("Cross-day generalization summary:")
    print(display.to_string(index=False))


def main():
    args = parse_args()
    turns = sorted(set(args.turns))

    if any(turn < 1 for turn in turns):
        raise ValueError("Turn numbers must be positive integers.")

    train_df, features, dates = load_data()
    by_day = evaluate_leave_one_day_out(train_df, features, dates, turns)
    summary = build_summary(by_day)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    by_day_path = RESULTS_DIR / "by_day.csv"
    summary_path = RESULTS_DIR / "summary.csv"

    by_day.to_csv(by_day_path, index=False)
    summary.to_csv(summary_path, index=False)

    figure_path = make_figure(by_day, summary)

    print_summary(summary)
    print()
    print(f"Saved per-day results to: {by_day_path.relative_to(REPO_ROOT)}")
    print(f"Saved summary to: {summary_path.relative_to(REPO_ROOT)}")
    print(f"Saved figure to: {figure_path.relative_to(REPO_ROOT)}")
    print("Validation and test splits were NOT used.")
    print(
        "Interpretation: similar accuracy across held-out dates suggests the model "
        "is learning patterns that generalize across the sampled collection days."
    )


if __name__ == "__main__":
    main()
