"""Add conservative combat features without modifying existing datasets.

Run from repository root:
    python3 src/add_combat_features.py

Input:
    data/processed/game_states_expanded.csv
    data/raw/expanded_work/replays/YYYY-MM-DD/*.json
    data/raw/card_metadata/cards.csv

Output:
    data/processed/game_states_combat.csv

This preserves Experiments A/B/C. The new features are:
  - active HP fraction (current HP / max HP)
  - number of Energy cards attached to the active Pokemon
  - whether at least one printed attack Energy cost can be satisfied

The last feature deliberately reports missing (rather than guessing) when
special Energy or unfamiliar attack-cost notation prevents a confident answer.
It measures printed-cost affordability, NOT whether a Pokemon is legally able
to attack this turn, nor damage or knockout potential.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from preprocess_expanded import get_frames


STATES_PATH = Path("data/processed/game_states_expanded.csv")
REPLAYS_DIR = Path("data/raw/expanded_work/replays")
CARDS_PATH = Path("data/raw/card_metadata/cards.csv")
OUTPUT_PATH = Path("data/processed/game_states_combat.csv")

FEATURES = [
    f"p{player}_{name}"
    for player in (1, 2)
    for name in (
        "active_hp_fraction",
        "active_energy_count",
        "active_printed_attack_cost_met",
    )
]

# '●' represents one generic/colorless Energy requirement in this catalog.
COST_TOKEN = re.compile(r"\{([A-Za-z])\}|(●)")
BASIC_ENERGY = re.compile(r"Basic\s+\{([A-Za-z])\}\s+Energy", re.IGNORECASE)


def parse_attack_cost(text):
    """Return (typed requirements, generic count), or None if unsupported."""
    cost = re.sub(r"\s+", "", (text or ""))
    if not cost or cost.lower() == "n/a":
        return None

    tokens = list(COST_TOKEN.finditer(cost))
    if not tokens or "".join(m.group(0) for m in tokens) != cost:
        return None

    types = Counter()
    generic = 0
    for match in tokens:
        if match.group(1):
            symbol = match.group(1).upper()
            if symbol == "C":
                generic += 1
            else:
                types[symbol] += 1
        else:
            generic += 1
    return types, generic


def load_attack_costs():
    """Index Pokémon attack costs by card ID, retaining unparsed attacks."""
    if not CARDS_PATH.is_file():
        raise FileNotFoundError(f"Missing card catalog: {CARDS_PATH}")

    attacks = {}
    with CARDS_PATH.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            stage = (row.get("Stage (Pokémon)/Type (Energy and Trainer)") or "").strip()
            if stage not in {"Basic Pokémon", "Stage 1 Pokémon", "Stage 2 Pokémon"}:
                continue
            card_id = (row.get("Card ID") or "").strip()
            if not card_id.isdigit():
                continue
            move = (row.get("Move Name") or "").strip()
            if not move or move.startswith("[") or move.lower() == "tera":
                continue  # Ability or non-attack marker.
            attacks.setdefault(int(card_id), []).append(
                parse_attack_cost(row.get("Cost"))
            )
    return attacks


def can_pay_cost(parsed_cost, energy_cards):
    """True/False/None based on recognized basic Energy; special is uncertain.

    True means known basic Energy alone pays the printed cost.
    False is returned only when all attached Energy is recognized basic Energy
    and the printed cost cannot be paid. Anything else is unknown (None).
    """
    if parsed_cost is None:
        return None
    required_types, generic = parsed_cost
    basics = Counter()
    has_unrecognized_energy = False

    for energy in energy_cards:
        if not isinstance(energy, dict):
            has_unrecognized_energy = True
            continue
        name = energy.get("name") or ""
        match = BASIC_ENERGY.fullmatch(name.strip())
        if match:
            basics[match.group(1).upper()] += 1
        else:
            has_unrecognized_energy = True

    # Basic Energy satisfying the typed portion cannot also satisfy generic.
    can_pay_with_basics = (
        all(basics[t] >= number for t, number in required_types.items())
        and sum(basics.values()) >= sum(required_types.values()) + generic
    )
    if can_pay_with_basics:
        return True
    return None if has_unrecognized_energy else False


def printed_attack_cost_met(card_id, energy_cards, attacks):
    """1 if a known affordable attack exists; 0 only if none are affordable.

    None means ambiguous due to special Energy, unsupported move notation, or
    no usable attack metadata. This does not account for attack restrictions.
    """
    costs = attacks.get(card_id)
    if not costs:
        return None

    unknown = False
    for cost in costs:
        status = can_pay_cost(cost, energy_cards)
        if status is True:
            return 1
        if status is None:
            unknown = True
    return None if unknown else 0


def active_combat_features(player, attacks):
    active = player.get("active") or []
    pokemon = next((p for p in active if isinstance(p, dict)), None)
    if pokemon is None:
        return {"active_hp_fraction": None, "active_energy_count": 0,
                "active_printed_attack_cost_met": None}

    hp = pokemon.get("hp")
    max_hp = pokemon.get("maxHp")
    hp_fraction = float(hp) / float(max_hp) if hp is not None and max_hp and float(max_hp) > 0 else None

    energy_cards = pokemon.get("energyCards") or []
    card_id = int(pokemon.get("id") or 0)
    return {
        "active_hp_fraction": hp_fraction,
        "active_energy_count": len(energy_cards),
        "active_printed_attack_cost_met": printed_attack_cost_met(card_id, energy_cards, attacks),
    }


def main():
    if not STATES_PATH.is_file():
        raise FileNotFoundError(f"Missing expanded states: {STATES_PATH}")
    if not REPLAYS_DIR.is_dir():
        raise FileNotFoundError(f"Missing replay directory: {REPLAYS_DIR}")

    states = pd.read_csv(STATES_PATH)
    if states.duplicated(["game_id", "turn"]).any():
        raise ValueError("Duplicate game_id/turn keys in expanded states")
    if any(column in states for column in FEATURES):
        raise ValueError("Combat columns already present in source dataset")

    keys = set(zip(states["game_id"].astype(int), states["turn"].astype(int)))
    game_ids = set(states["game_id"].astype(int))
    attacks = load_attack_costs()
    print(f"Loaded {len(game_ids)} games, {len(states)} snapshots, and attack costs for {len(attacks)} cards.")

    feature_rows = []
    found_keys = set()
    replay_files = sorted(REPLAYS_DIR.rglob("*.json"))
    for path in replay_files:
        with path.open(encoding="utf-8") as handle:
            replay = json.load(handle)
        raw_id = (replay.get("info") or {}).get("EpisodeId", replay.get("id"))
        if raw_id is None or not str(raw_id).isdigit() or int(raw_id) not in game_ids:
            continue  # The eight skipped/unusable games do not belong in states.
        game_id = int(raw_id)
        seen_turns = set()
        for frame in get_frames(replay):
            current = frame.get("current")
            if not isinstance(current, dict):
                continue
            turn = current.get("turn", 0)
            if not isinstance(turn, int) or turn < 1 or turn in seen_turns:
                continue
            players = current.get("players", [])
            if not isinstance(players, list) or len(players) != 2:
                continue
            if current.get("firstPlayer") not in (0, 1):
                continue
            seen_turns.add(turn)
            key = (game_id, turn)
            if key not in keys:
                raise ValueError(f"Replay frame has no matching original row: {key} in {path}")
            if key in found_keys:
                raise ValueError(f"Duplicate replay frame for game and turn: {key}")

            row = {"game_id": game_id, "turn": turn}
            for player_num, player in enumerate(players, 1):
                extra = active_combat_features(player, attacks)
                row.update({f"p{player_num}_{name}": value for name, value in extra.items()})
            feature_rows.append(row)
            found_keys.add(key)

    missing = keys - found_keys
    if missing:
        raise ValueError(f"Could not match {len(missing)} existing snapshots to replay frames. Examples: {sorted(missing)[:5]}")

    additions = pd.DataFrame(feature_rows)
    if additions[["game_id", "turn"]].duplicated().any():
        raise ValueError("Duplicate keys in combat additions")
    merged = states.merge(additions, on=["game_id", "turn"], how="left", validate="one_to_one", sort=False)
    if len(merged) != len(states):
        raise ValueError("Row count changed while joining combat features")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    print(f"Replay JSON files scanned: {len(replay_files)}")
    print(f"Snapshots matched: {len(found_keys)}/{len(keys)}")
    print(f"New combat features: {len(FEATURES)}")
    for col in FEATURES:
        print(f"  {col}: missing={int(merged[col].isna().sum())} / {len(merged)}")
    for player in (1, 2):
        col = f"p{player}_active_printed_attack_cost_met"
        print(f"  Player {player} known affordable: {int((merged[col] == 1).sum())}; known not affordable: {int((merged[col] == 0).sum())}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("Existing expanded states and game splits were not changed.")


if __name__ == "__main__":
    main()
