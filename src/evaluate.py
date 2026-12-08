"""
evaluate.py — evaluation code for the Pokémon TCG winner-prediction project.
Jason

What is in here:
  1. Game-level train/validation/test split (70/15/15) and checks on the data and split
  2. Classification metrics: confusion matrix, accuracy, precision, recall, F1
  3. Data summary (game lengths, how many games reach each turn) and checkpoint choice
  4. Results table: every model scored on the VALIDATION split at each checkpoint turn
  5. PCA pictures: how mixed or separated the two winners look at each checkpoint turn
  6. Clustering: group validation games into similar types and check model accuracy per group

Two datasets (pick with --dataset; the default is the 4,992-game expanded set):
  expanded  data/processed/game_states_expanded.csv  -> results saved in outputs/expanded/
  original  data/processed/game_states.csv (999)     -> results saved in outputs/
Both use the same 17 game-state features.

Run from the repo root:
  python3 src/evaluate.py                     check data + split, print summaries
  python3 src/evaluate.py results             build and save the results tables
  python3 src/evaluate.py results --turns 4 8 use your own checkpoint turns
  python3 src/evaluate.py pca                 draw the PCA pictures (also accepts --turns)
  python3 src/evaluate.py clusters            per-cluster accuracy (also accepts --turns and --k)
  add --dataset original to any command to use the 999-game data, e.g.
  python3 src/evaluate.py results --dataset original
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to image files, no pop-up window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent  # so paths work from any directory
sys.path.insert(0, str(REPO_ROOT / "src"))  # so "import models" works from any directory
import models  # Dominic's models: prize baseline, logistic regression, tree, neural network

# The two datasets and their shared split files (do NOT regenerate the split files).
# Each dataset saves its results in its own folder, so one never overwrites the other.
DATASETS = {
    "expanded": {  # 4,992 games, Dominic's expanded set (merged Dec 7)
        "states": REPO_ROOT / "data/processed/game_states_expanded.csv",
        "splits": REPO_ROOT / "data/processed/game_splits_expanded.csv",
        "outputs": REPO_ROOT / "outputs/expanded",
    },
    "original": {  # 999 games, Yavuz's original set
        "states": REPO_ROOT / "data/processed/game_states.csv",
        "splits": REPO_ROOT / "data/processed/game_splits.csv",
        "outputs": REPO_ROOT / "outputs",
    },
}
DEFAULT_DATASET = "expanded"

# set by use_dataset() below; these start on the default dataset
STATES_PATH = SPLITS_PATH = OUTPUT_DIR = FIGURE_DIR = None

SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_NAMES = ["train", "validation", "test"]
SEED = 42  # fixed so everyone gets the same split every time

# Checkpoint turns for the results table. None = use choose_checkpoints() suggestion.
# To override, hard-code a list here, e.g. CHECKPOINT_TURNS = [2, 4, 6, 8, 10]
# Fixed at 2-10 for both datasets: the 80% rule picks these on the original data, and on the
# expanded data turn 10 is reached by 79.99% of games (3,993 of 4,992), so we keep it.
# Also the turns Dominic's final test uses.
CHECKPOINT_TURNS = [2, 4, 6, 8, 10]

# Feature lists: the 17 game-state features of the original data contract, in the same order.
# The expanded data has extra Pokemon columns (card ids, attack damage, ...); we leave those out
# so both datasets are scored on exactly the same features (as Dominic's "B_original_17").
PRIZE_FEATURES = ["p1_prizes_remaining", "p2_prizes_remaining"]
FEATURES = [
    "p1_went_first",
    "p1_prizes_remaining", "p2_prizes_remaining",
    "p1_hand_size", "p2_hand_size",
    "p1_deck_size", "p2_deck_size",
    "p1_pokemon_in_play", "p2_pokemon_in_play",
    "p1_active_hp", "p2_active_hp",
    "p1_total_hp", "p2_total_hp",
    "p1_total_energy", "p2_total_energy",
    "p1_active_has_status", "p2_active_has_status",
]
TREE_DEPTH = 3  # models.main() calls train_tree() with its default depth, which is 3

# Clustering settings
CLUSTER_TURNS = [6, 8, 10]  # turns where the models do better than guessing
ELBOW_KS = range(1, 9)  # numbers of clusters tried for the elbow plot
# Number of clusters. None = use the elbow suggestion. Either one number for every turn,
# or one per turn, e.g. CLUSTER_K = {6: 3, 8: 4, 10: 3}. The --k option overrides this.
CLUSTER_K = 3  # elbow curves bend only weakly; 3 keeps about 40-50 validation games per cluster
# Rare yes/no features left out of CLUSTERING only (models still use them). After scaling, a value
# that only a handful of games have looks extremely far away, so k-means wasted whole clusters on
# those few games: P2 went first in only 7 games, and status flags appear in 3-6 training games.
CLUSTER_EXCLUDE = ["p1_went_first", "p1_active_has_status", "p2_active_has_status"]
MIN_CLUSTER_GAMES = 15  # clusters with fewer validation games are "too small to trust"

PCA_VARIANCE_TARGET = 0.90  # "keep enough components to hold 90% of the variation"


# game splits
def make_game_split(states, ratios=SPLIT_RATIOS, seed=SEED):
    # assign each game to train validate or test
    # this is how data/processed/game_splits.csv was made (seed 42 gives the same file again).
    # it is not called anywhere: the split file is shared with Dominic and must not be rewritten
    game_ids = np.sort(states["game_id"].unique())  # sort first so the seed is reproducible
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(game_ids)

    n = len(shuffled)
    n_train = int(round(ratios["train"] * n))
    n_val = int(round(ratios["validation"] * n))
    n_test = n - n_train - n_val

    labels = ["train"] * n_train + ["validation"] * n_val + ["test"] * n_test
    splits = pd.DataFrame({"game_id": shuffled, "split": labels})
    return splits.sort_values("game_id").reset_index(drop=True)


def check_states(states):
    # error checking incoming data for usability
    required = ["game_id", "turn", "p1_wins"] + FEATURES
    missing = set(required) - set(states.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    # only the columns we use must be complete (extra expanded columns may have blanks)
    if states[required].isna().any().any():
        raise ValueError("Game states contain NaN values.")
    if states.duplicated(["game_id", "turn"]).any():
        raise ValueError("Duplicate (game_id, turn) rows.")
    if (states.groupby("game_id")["p1_wins"].nunique() > 1).any():
        raise ValueError("p1_wins changes within a game; the label must be constant per game.")
    if not states["p1_wins"].isin([0, 1]).all():
        raise ValueError("p1_wins must be 0 or 1.")
    for col in ("p1_prizes_remaining", "p2_prizes_remaining"):
        if not states[col].between(0, 6).all():
            raise ValueError(f"{col} must be between 0 and 6.")
        ordered = states.sort_values(["game_id", "turn"])
        if (ordered.groupby("game_id")[col].diff() > 0).any():
            raise ValueError(f"{col} increases within a game.")
    turns = states.groupby("game_id")["turn"].agg(["min", "max", "count"])
    if ((turns["min"] != 1) | (turns["max"] != turns["count"])).any():
        raise ValueError("Turns must be contiguous and start at 1 within each game.")


def check_split(states, splits, ratios=SPLIT_RATIOS):
    # error checking invalid splits
    bad = set(splits["split"]) - set(SPLIT_NAMES)
    if bad:
        raise ValueError(f"Unknown split names: {sorted(bad)}")

    # every game appears exactly once in the split file
    if splits["game_id"].duplicated().any():
        raise ValueError("A game_id appears more than once in the split file.")

    # every game in the data has a split, and the split file has no extra games
    data_games = set(states["game_id"])
    split_games = set(splits["game_id"])
    if data_games != split_games:
        missing = data_games - split_games
        extra = split_games - data_games
        raise ValueError(f"Split/data mismatch. Missing: {sorted(missing)[:5]} Extra: {sorted(extra)[:5]}")

    # after joining, every row of a game must land in a single split
    merged = states.merge(splits, on="game_id")
    if (merged.groupby("game_id")["split"].nunique() > 1).any():
        raise ValueError("Rows from the same game ended up in different splits.")

    # group sizes match 70/15/15
    n = len(splits)
    counts = splits["split"].value_counts()
    for name in SPLIT_NAMES:
        if abs(counts.get(name, 0) - ratios[name] * n) > 1:
            raise ValueError(f"Split '{name}' has {counts.get(name, 0)} games; expected about {ratios[name] * n:.1f}.")


def summarize_split(states, splits):
    # per split - number of games, number of rows, and Player 1 win rate
    merged = states.merge(splits, on="game_id")
    per_game = merged.groupby("game_id").agg(split=("split", "first"), p1_wins=("p1_wins", "first"))
    summary = pd.DataFrame({
        "games": per_game.groupby("split").size(),
        "rows": merged.groupby("split").size(),
        "p1_win_rate": per_game.groupby("split")["p1_wins"].mean().round(3),
    })
    return summary.reindex(["train", "validation", "test"])


# data summary and checkpoints
def summarize_data(states):
    # one row per game: its label, who went first, and its last turn (= game length)
    per_game = states.groupby("game_id").agg(
        p1_wins=("p1_wins", "first"),
        p1_went_first=("p1_went_first", "first"),
        length=("turn", "max"),
    )
    n_games = len(per_game)

    # the first player wins if (P1 went first and P1 won) or (P2 went first and P2 won)
    first_player_won = per_game["p1_went_first"] == per_game["p1_wins"]

    summary = {
        "games": n_games,
        "rows": len(states),
        "p1_win_pct": 100 * per_game["p1_wins"].mean(),
        "first_player_win_pct": 100 * first_player_won.mean(),
        "length_min": int(per_game["length"].min()),
        "length_median": float(per_game["length"].median()),
        "length_mean": float(per_game["length"].mean()),
        "length_max": int(per_game["length"].max()),
    }

    # for each turn: how many games are still going (reach that turn)
    all_turns = np.arange(1, summary["length_max"] + 1)
    games_reaching = [(per_game["length"] >= t).sum() for t in all_turns]
    coverage = pd.DataFrame({"turn": all_turns, "games": games_reaching})
    coverage["pct"] = (100 * coverage["games"] / n_games).round(1)
    return summary, coverage


def choose_checkpoints(states, min_fraction=0.8):
    # even turns that at least min_fraction of all games reach
    # (later turns only contain long games, so we stop where too many games have ended)
    lengths = states.groupby("game_id")["turn"].max()
    max_turn = int(lengths.max())
    return [t for t in range(2, max_turn + 1, 2) if (lengths >= t).mean() >= min_fraction]


def suggest_checkpoints(candidates, max_count=5):
    # pick up to max_count turns spread from the earliest to the latest candidate
    if len(candidates) <= max_count:
        return list(candidates)
    picks = np.linspace(0, len(candidates) - 1, max_count).round().astype(int)
    return [candidates[i] for i in sorted(set(picks))]


# models scored on validation
def majority_class(y_train):
    # the label that is more common in the training data (ties go to 1 = P1 wins)
    return 1 if np.mean(y_train) >= 0.5 else 0


def full_features(df):
    # the 17 game-state features (never ids, the label, or the split name)
    return [col for col in FEATURES if col in df.columns]


def validation_predictions(train, val):
    # train every model on the training rows and return its predictions on the validation rows
    y_train = train["p1_wins"]
    features = full_features(train)

    prize_lr = models.train_logistic(train[PRIZE_FEATURES], y_train)
    full_lr = models.train_logistic(train[features], y_train)
    l1_lr = models.train_l1_logistic(train[features], y_train)
    tree = models.train_tree(train[features], y_train, max_depth=TREE_DEPTH)
    # the network's scaler: holds out part of the TRAINING rows to decide when to stop
    network, scaler, _ = models.train_neural_network(train[features], y_train)

    return {
        "Majority": np.full(len(val), majority_class(y_train)),
        "Prize baseline": models.prize_baseline(val["p1_prizes_remaining"], val["p2_prizes_remaining"]),
        "Prize-only LR": prize_lr.predict(val[PRIZE_FEATURES]),
        "Full LR": full_lr.predict(val[features]),
        "L1 LR": l1_lr.predict(val[features]),
        f"Tree (depth {TREE_DEPTH})": tree.predict(val[features]),
        "Neural net": models.predict_neural_network(network, scaler, val[features]),
    }


def build_results_table(states, splits, turns):
    # train on train games, score on validation games per checkpoint
    merged = states.merge(splits, on="game_id", validate="many_to_one")
    rows = []
    for turn in turns:
        at_turn = merged[merged["turn"] == turn]  # one row per game that reached this turn
        train = at_turn[at_turn["split"] == "train"]
        val = at_turn[at_turn["split"] == "validation"]
        if train["p1_wins"].nunique() < 2 or len(val) == 0:
            print(f"Turn {turn}: not enough data, skipped")
            continue

        # games where one player is ahead on prize cards
        not_tied = (val["p1_prizes_remaining"] != val["p2_prizes_remaining"]).to_numpy()

        for model_name, y_pred in validation_predictions(train, val).items():
            m = classification_metrics(val["p1_wins"], y_pred)
            untied = classification_metrics(val["p1_wins"][not_tied], np.asarray(y_pred)[not_tied])
            rows.append({
                "turn": turn,
                "model": model_name,
                "n": m["n"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "macro_f1": m["macro_f1"],
                "n_not_tied": untied["n"],
                "accuracy_not_tied": untied["accuracy"],  # blank if every game is tied
            })

    long_table = pd.DataFrame(rows)

    # wide accuracy table: one row per turn, one column per model
    model_order = list(dict.fromkeys(long_table["model"]))  # keep the order models were added
    accuracy = long_table.pivot(index="turn", columns="model", values="accuracy")[model_order]
    games = long_table.groupby("turn")["n"].first().rename("Games")
    accuracy_table = pd.concat([games, accuracy], axis=1)
    return accuracy_table, long_table


def to_markdown(df, digits=3):
    # simple markdown table (avoids needing the extra "tabulate" package)
    def fmt(x):
        if isinstance(x, float):
            return "–" if np.isnan(x) else f"{x:.{digits}f}"
        return str(x)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + body)


# PCA pictures for evaluation
def fit_pca(train_features):
    # puts every feature on the same scale and finds the directions with most variation
    # learned from training rowse
    pipeline = Pipeline([("scale", StandardScaler()), ("pca", PCA(random_state=SEED))])
    return pipeline.fit(train_features)


def components_needed(variance_shares, target=PCA_VARIANCE_TARGET):
    return int(np.argmax(np.cumsum(variance_shares) >= target)) + 1


def top_weights(weights, feature_names, count=5):
    # biggest weight, either sign
    order = np.argsort(-np.abs(weights))[:count]
    return [(feature_names[i], float(weights[i])) for i in order]


def pca_pictures(states, splits, turns):
    # per checkpoint turn: learn PCA on train games, draw validation games
    # in 2-D, colored by who actually won (winner used for color only)
    merged = states.merge(splits, on="game_id", validate="many_to_one")
    panels, rows = [], []
    for turn in turns:
        at_turn = merged[merged["turn"] == turn]
        train = at_turn[at_turn["split"] == "train"]
        val = at_turn[at_turn["split"] == "validation"]
        if len(train) < 2 or len(val) == 0:
            print(f"Turn {turn}: not enough data, skipped")
            continue

        features = full_features(train)
        pipeline = fit_pca(train[features])
        pca = pipeline.named_steps["pca"]
        shares = pca.explained_variance_ratio_  # share of the training variation per component
        points = pipeline.transform(val[features])[:, :2]  # each game's position on components 1 and 2

        panels.append((turn, points, val["p1_wins"].to_numpy(), shares[:2].sum()))
        rows.append({
            "turn": turn,
            "component_1": shares[0],
            "component_2": shares[1],
            "total_2_components": shares[:2].sum(),
            "components_for_90pct": components_needed(shares),
            "features": len(features),
        })

        print(f"Turn {turn}: components 1+2 keep {100 * shares[:2].sum():.1f}% of the variation; "
              f"{components_needed(shares)} of {len(features)} components keep 90%")
        print("  heaviest features in component 1:")
        for name, weight in top_weights(pca.components_[0], features):
            print(f"    {name:24s} {weight:+.3f}")

    if not panels:
        raise ValueError("No turn had enough data for PCA.")
    plot_pca_panels(panels, FIGURE_DIR / "pca_by_turn.png")
    return pd.DataFrame(rows)


def plot_pca_panels(panels, path):
    # one scatter plot per turn
    columns = min(3, len(panels))
    n_rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(n_rows, columns, figsize=(5 * columns, 4.5 * n_rows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (turn, points, winners, kept) in zip(axes.flat, panels):
        for label, name, color in ((1, "Player 1 won", "tab:blue"), (0, "Player 2 won", "tab:orange")):
            mine = winners == label
            ax.scatter(points[mine, 0], points[mine, 1], s=18, alpha=0.65, color=color, label=name)
        ax.set_title(f"Turn {turn}: {len(winners)} validation games\n"
                     f"2 components keep {100 * kept:.1f}% of variation")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.legend(loc="upper right", fontsize=8)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Clustering (Lecture 15). Groups similar games so we can see WHERE models go wrong.
# It is never a model and never a model input.
def fit_kmeans(train_scaled, k):
    # k-means with 10 different random starts, keeping the best; fixed seed so results repeat
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(train_scaled)


def elbow_values(train_scaled, ks=ELBOW_KS):
    # k-means objective (total squared distance from each game to its cluster center) for each k
    return [fit_kmeans(train_scaled, k).inertia_ for k in ks]


def suggest_k(ks, inertias):
    # the "bend" of the elbow: the k where the drop in the objective slows down the most
    # (largest second difference). Only a suggestion; look at the plot and override if needed.
    drops = -np.diff(inertias)  # improvement from adding each extra cluster
    slowdowns = drops[:-1] - drops[1:]  # how much smaller the next improvement is
    return list(ks)[int(np.argmax(slowdowns)) + 1]


def plot_elbow(turn, ks, inertias, chosen_k, path):
    # line plot of the objective against k, with the chosen k marked
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(list(ks), inertias, marker="o")
    ax.axvline(chosen_k, color="gray", linestyle="--", label=f"chosen k = {chosen_k}")
    ax.set_title(f"Elbow method, turn {turn} (training games)")
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Total squared distance to cluster centers")
    ax.set_xticks(list(ks))
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def pick_k(turn, suggested, k=None):
    # the --k option wins, then CLUSTER_K (one number or one per turn), then the elbow suggestion
    if k is not None:
        return k
    if isinstance(CLUSTER_K, dict):
        return CLUSTER_K.get(turn, suggested)
    return CLUSTER_K or suggested


def cluster_analysis(states, splits, turns=CLUSTER_TURNS, k=None):
    # for each turn: group train games with k-means, put each validation game in its nearest group,
    # then score every model separately on each group of validation games
    merged = states.merge(splits, on="game_id", validate="many_to_one")
    accuracy_rows, profile_rows = [], []
    for turn in turns:
        at_turn = merged[merged["turn"] == turn]
        train = at_turn[at_turn["split"] == "train"]
        val = at_turn[at_turn["split"] == "validation"]
        if train["p1_wins"].nunique() < 2 or len(val) == 0:
            print(f"Turn {turn}: not enough data, skipped")
            continue

        # features only (never the winner); scaler learned on train rows so distances are fair
        features = [col for col in full_features(train) if col not in CLUSTER_EXCLUDE]
        scaler = StandardScaler().fit(train[features])
        train_scaled = scaler.transform(train[features])
        val_scaled = scaler.transform(val[features])

        # elbow: try k = 1..8 on train rows and suggest where the curve bends
        inertias = elbow_values(train_scaled)
        suggested = suggest_k(ELBOW_KS, inertias)
        chosen = pick_k(turn, suggested, k)
        plot_elbow(turn, ELBOW_KS, inertias, chosen, FIGURE_DIR / f"elbow_turn{turn}.png")
        print(f"Turn {turn}: elbow values " + ", ".join(f"k={kk}: {v:.0f}" for kk, v in zip(ELBOW_KS, inertias)))
        print(f"  suggested k = {suggested}, using k = {chosen}")

        # final clusters: learned on train games, validation games assigned to the nearest center
        kmeans = fit_kmeans(train_scaled, chosen)
        val_cluster = kmeans.predict(val_scaled)
        train_counts = np.bincount(kmeans.labels_, minlength=chosen)

        # model predictions come from the same function as the results table (no other training)
        predictions = validation_predictions(train, val)
        y_val = val["p1_wins"].to_numpy()

        for c in range(chosen):
            mine = val_cluster == c
            n = int(mine.sum())
            row = {
                "turn": turn,
                "cluster": c,
                "n": n,
                "train_games": int(train_counts[c]),
                "p1_win_pct": 100 * y_val[mine].mean() if n else float("nan"),
                "too_small": n < MIN_CLUSTER_GAMES,
            }
            for model_name, y_pred in predictions.items():
                if n:
                    m = classification_metrics(y_val[mine], np.asarray(y_pred)[mine])
                    row[f"{model_name} accuracy"] = m["accuracy"]
                    row[f"{model_name} macro_f1"] = m["macro_f1"]
                else:
                    row[f"{model_name} accuracy"] = row[f"{model_name} macro_f1"] = float("nan")
            accuracy_rows.append(row)

            # plain description: average of each feature in this cluster, in the ORIGINAL units
            profile = {"turn": turn, "cluster": c, "n": n, "too_small": n < MIN_CLUSTER_GAMES}
            profile.update(val.loc[mine, full_features(val)].mean().round(2).to_dict())
            profile_rows.append(profile)

    return pd.DataFrame(accuracy_rows), pd.DataFrame(profile_rows)


# metrics
def confusion_counts(y_true, y_pred, positive=1):
    # counts of TP, FP, FN, TN, given a positive = p1 win
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true has shape {y_true.shape} but y_pred has shape {y_pred.shape}")
    for name, arr in (("y_true", y_true), ("y_pred", y_pred)):
        if not np.isin(arr, [0, 1]).all():
            raise ValueError(f"{name} must contain only 0/1 labels (threshold probabilities first).")

    actual_pos = y_true == positive
    pred_pos = y_pred == positive
    return {
        "tp": int(np.sum(actual_pos & pred_pos)),
        "fp": int(np.sum(~actual_pos & pred_pos)),
        "fn": int(np.sum(actual_pos & ~pred_pos)),
        "tn": int(np.sum(~actual_pos & ~pred_pos)),
    }


def _safe_divide(numerator, denominator):
    # precision is undefined if the model never predicts positive - report NaN
    # so that undefined != always wrong
    return numerator / denominator if denominator > 0 else float("nan")


def classification_metrics(y_true, y_pred, positive=1):
    # accuracy, precision, recall, and F1
    c = confusion_counts(y_true, y_pred, positive)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]

    accuracy = _safe_divide(tp + tn, tp + tn + fp + fn)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * tp, 2 * tp + fp + fn)  # equals 2PR/(P+R); 0 (not NaN) when P=R=0

    # F1 with P2 wins as the positive class: swap TP<->TN and FP<->FN
    f1_other = _safe_divide(2 * tn, 2 * tn + fn + fp)

    return {
        **c,
        "n": tp + fp + fn + tn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_other_class": f1_other,
        "macro_f1": (f1 + f1_other) / 2,  # NaN if either F1 is undefined
    }


# command line
def use_dataset(name):
    # point every path at the chosen dataset (its data, split file, and output folder)
    global STATES_PATH, SPLITS_PATH, OUTPUT_DIR, FIGURE_DIR
    STATES_PATH = DATASETS[name]["states"]
    SPLITS_PATH = DATASETS[name]["splits"]
    OUTPUT_DIR = DATASETS[name]["outputs"]
    FIGURE_DIR = OUTPUT_DIR / "figures"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def shown(path):
    # path relative to the repo root, for printing
    return str(Path(path).relative_to(REPO_ROOT))


def load_and_check():
    # load the real data and the EXISTING split file, and stop if anything looks wrong
    states = pd.read_csv(STATES_PATH)
    check_states(states)
    splits = pd.read_csv(SPLITS_PATH)
    check_split(states, splits)
    return states, splits


def run_summary():
    states, splits = load_and_check()
    print(f"Data: {shown(STATES_PATH)}")
    print("Data and split checks passed.\n")
    print("Split summary:")
    print(summarize_split(states, splits), "\n")

    summary, coverage = summarize_data(states)
    print("Data summary:")
    print(f"  games: {summary['games']}, rows: {summary['rows']}")
    print(f"  Player 1 wins: {summary['p1_win_pct']:.1f}%")
    print(f"  Player who went first wins: {summary['first_player_win_pct']:.1f}%")
    print(f"  game length (final turn): min {summary['length_min']}, median {summary['length_median']:.0f}, "
          f"mean {summary['length_mean']:.1f}, max {summary['length_max']}\n")

    # the full turn-by-turn table is long (one very long game), so save it and print the start
    coverage.to_csv(OUTPUT_DIR / "turn_coverage.csv", index=False)
    print(f"Games reaching each turn (first 20 turns; full table in {shown(OUTPUT_DIR / 'turn_coverage.csv')}):")
    print(coverage.head(20).to_string(index=False), "\n")

    candidates = choose_checkpoints(states)
    print(f"Even turns reached by at least 80% of games: {candidates}")
    print(f"Suggested checkpoints: {suggest_checkpoints(candidates)}")
    print("(override with CHECKPOINT_TURNS at the top of this file or --turns)")


def run_results(turns=None):
    states, splits = load_and_check()
    if turns is None:
        turns = CHECKPOINT_TURNS or suggest_checkpoints(choose_checkpoints(states))
    print(f"Data: {shown(STATES_PATH)}")
    print(f"Checkpoint turns: {turns}  (all scores on the VALIDATION split)\n")

    accuracy_table, long_table = build_results_table(states, splits, turns)

    accuracy_table.to_csv(OUTPUT_DIR / "results_accuracy.csv")
    long_table.to_csv(OUTPUT_DIR / "results_full_metrics.csv", index=False)

    accuracy_md = to_markdown(accuracy_table.reset_index().rename(columns={"turn": "Turn"}))
    full_md = to_markdown(long_table)
    with open(OUTPUT_DIR / "results.md", "w") as f:
        f.write("## Validation accuracy by turn\n\n" + accuracy_md + "\n\n")
        f.write("## Validation metrics (positive class = Player 1 wins)\n\n" + full_md + "\n\n")
        f.write("The prize baseline predicts Player 1 whenever prize cards are tied. "
                "`n_not_tied` and `accuracy_not_tied` cover only games where one player is ahead on prizes.\n")

    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("Validation accuracy:")
        print(accuracy_table, "\n")
        print("All validation metrics:")
        print(long_table.to_string(index=False))
    print(f"\nSaved results_accuracy.csv, results_full_metrics.csv, results.md in {shown(OUTPUT_DIR)}/")


def run_pca(turns=None):
    # command line wrapper
    states, splits = load_and_check()
    if turns is None:
        turns = CHECKPOINT_TURNS or suggest_checkpoints(choose_checkpoints(states))
    print(f"Data: {shown(STATES_PATH)}")
    print(f"PCA at turns {turns} (fit on train games, drawn for VALIDATION games)\n")
    table = pca_pictures(states, splits, turns)
    table.to_csv(OUTPUT_DIR / "pca_variance.csv", index=False)
    print("\n" + table.round(3).to_string(index=False))
    print(f"\nSaved {shown(FIGURE_DIR / 'pca_by_turn.png')} and {shown(OUTPUT_DIR / 'pca_variance.csv')}")


def run_clusters(turns=None, k=None):
    # command line wrapper: run the cluster analysis and save both tables
    states, splits = load_and_check()
    turns = turns or CLUSTER_TURNS
    print(f"Data: {shown(STATES_PATH)}")
    print(f"Clusters at turns {turns} (fit on train games, scored on VALIDATION games)\n")
    accuracy, profiles = cluster_analysis(states, splits, turns, k)
    accuracy.to_csv(OUTPUT_DIR / "cluster_accuracy.csv", index=False)
    profiles.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.float_format", "{:.3f}".format):
        print("\nValidation accuracy per cluster:")
        keep = ["turn", "cluster", "n", "train_games", "p1_win_pct", "too_small"]
        print(accuracy[keep + [c for c in accuracy.columns if c.endswith("accuracy")]].to_string(index=False))
        print("\nCluster profiles (average of each feature, original units):")
        print(profiles.to_string(index=False))
    small = accuracy[accuracy["too_small"]]
    if len(small):
        print("\nToo small to trust (fewer than "
              f"{MIN_CLUSTER_GAMES} validation games): "
              + ", ".join(f"turn {r.turn} cluster {r.cluster} (n={r.n})" for r in small.itertuples()))
    print(f"\nSaved cluster_accuracy.csv, cluster_profiles.csv, figures/elbow_turn*.png in {shown(OUTPUT_DIR)}/")


def main():
    parser = argparse.ArgumentParser(description="Evaluation for the Pokémon TCG winner-prediction project.")
    datasets = list(DATASETS)
    parser.add_argument("--dataset", choices=datasets, default=DEFAULT_DATASET,
                        help=f"which data to use (default {DEFAULT_DATASET})")
    sub = parser.add_subparsers(dest="command")
    results = sub.add_parser("results", help="build and save the validation results tables")
    results.add_argument("--turns", type=int, nargs="+", help="checkpoint turns, e.g. --turns 2 4 6 8 10")
    pca = sub.add_parser("pca", help="draw PCA pictures (evaluation only, not a model)")
    pca.add_argument("--turns", type=int, nargs="+", help="turns to draw, e.g. --turns 2 8")
    clusters = sub.add_parser("clusters", help="per-cluster error analysis (evaluation only, not a model)")
    clusters.add_argument("--turns", type=int, nargs="+", help="turns to analyze, default 6 8 10")
    clusters.add_argument("--k", type=int, help="number of clusters for every turn (default: elbow suggestion)")
    # let --dataset also be written after the command, e.g. "results --dataset original"
    for command in (results, pca, clusters):
        command.add_argument("--dataset", choices=datasets, default=argparse.SUPPRESS,
                             help=f"which data to use (default {DEFAULT_DATASET})")
    args = parser.parse_args()
    use_dataset(args.dataset)

    if args.command == "results":
        run_results(args.turns)
    elif args.command == "pca":
        run_pca(args.turns)
    elif args.command == "clusters":
        run_clusters(args.turns, args.k)
    else:
        run_summary()


use_dataset(DEFAULT_DATASET)  # so the functions also work when evaluate.py is imported

if __name__ == "__main__":
    main()
