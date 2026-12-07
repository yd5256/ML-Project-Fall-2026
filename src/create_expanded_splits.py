"""
create_expanded_splits.py — Split expanded Pokémon TCG games.

Creates one reproducible 70/15/15 train/validation/test
split by game_id.

Experiments B and C will use the same split.

Run from the repository root:
    python3 src/create_expanded_splits.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


INPUT_PATH = Path("data/processed/game_states_expanded.csv")
OUTPUT_PATH = Path("data/processed/game_splits_expanded.csv")

RANDOM_STATE = 42


def main():
    df = pd.read_csv(INPUT_PATH)

    # Check that each game has one consistent winner.
    labels_per_game = df.groupby("game_id")["p1_wins"].nunique()

    if (labels_per_game != 1).any():
        raise ValueError("Some games have inconsistent winner labels.")

    # One row per game, not one row per turn.
    games = df[["game_id", "p1_wins"]].drop_duplicates()

    # First split: 70% training, 30% held out.
    train, remaining = train_test_split(
        games,
        test_size=0.30,
        stratify=games["p1_wins"],
        random_state=RANDOM_STATE,
    )

    # Split held-out games equally into validation and test.
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        stratify=remaining["p1_wins"],
        random_state=RANDOM_STATE,
    )

    # Assign each complete game to exactly one split.
    train = train[["game_id"]].copy()
    validation = validation[["game_id"]].copy()
    test = test[["game_id"]].copy()

    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"

    splits = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )

    splits = splits.sort_values("game_id").reset_index(drop=True)

    # Verify every game appears exactly once.
    assert len(splits) == len(games)
    assert splits["game_id"].is_unique

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(OUTPUT_PATH, index=False)

    print(f"Total games: {len(games)}")
    print()
    print("Split counts:")
    print(splits["split"].value_counts())
    print()
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
