"""
preprocess_expanded.py — Expanded Pokémon TCG preprocessing.

Based on Yavuz's original preprocessing script.

Adds active Pokémon IDs, maximum HP, retreat cost,
ability presence, and maximum fixed printed attack damage.

Run from the repository root:
    python3 src/preprocess_expanded.py

Currently writes to:
    data/processed/game_states_sample.csv
"""

import csv
import json
import re
from pathlib import Path


INPUT_DIR = Path("data/raw/sample_work/replays")
OUTPUT_PATH = Path("data/processed/game_states_sample.csv")
CARD_METADATA_PATH = Path("data/raw/card_metadata/cards.csv")


FIELDNAMES = [
    "game_id",
    "source_date",
    "turn",
    "p1_went_first",
    "p1_prizes_remaining",
    "p2_prizes_remaining",
    "p1_hand_size",
    "p2_hand_size",
    "p1_deck_size",
    "p2_deck_size",
    "p1_pokemon_in_play",
    "p2_pokemon_in_play",
    "p1_active_hp",
    "p2_active_hp",
    "p1_active_pokemon_id",
    "p2_active_pokemon_id",
    "p1_active_max_hp",
    "p2_active_max_hp",
    "p1_active_retreat_cost",
    "p2_active_retreat_cost",
    "p1_active_has_ability",
    "p2_active_has_ability",
    "p1_active_max_fixed_attack_damage",
    "p2_active_max_fixed_attack_damage",
    "p1_total_hp",
    "p2_total_hp",
    "p1_total_energy",
    "p2_total_energy",
    "p1_active_has_status",
    "p2_active_has_status",
    "p1_wins",
]


def load_card_metadata():
    # The card CSV contains multiple rows per Pokémon,
    # usually one row for each attack or ability.
    card_lookup = {}

    with open(CARD_METADATA_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            card_id_text = (row.get("Card ID") or "").strip()

            if not card_id_text.isdigit():
                continue

            card_id = int(card_id_text)

            if card_id not in card_lookup:
                card_lookup[card_id] = {
                    "retreat_cost": 0,
                    "has_ability": 0,
                    "max_fixed_attack_damage": 0,
                }

            card = card_lookup[card_id]

            # Missing retreat cost represents zero for this dataset.
            retreat = (row.get("Retreat") or "").strip()

            if re.fullmatch(r"\d+(?:\.0+)?", retreat):
                card["retreat_cost"] = int(float(retreat))

            move_name = (row.get("Move Name") or "").strip()

            if move_name.startswith("[Ability]"):
                card["has_ability"] = 1

            # Only include attacks with purely numeric printed damage.
            # Variable attacks such as "30×" or "60+" are excluded.
            damage = (row.get("Damage") or "").strip()

            if (
                move_name
                and not move_name.startswith("[")
                and re.fullmatch(r"\d+", damage)
            ):
                card["max_fixed_attack_damage"] = max(
                    card["max_fixed_attack_damage"],
                    int(damage),
                )

    return card_lookup


def get_player_features(player, card_lookup):
    active = [
        pokemon
        for pokemon in (player.get("active") or [])
        if isinstance(pokemon, dict)
    ]

    bench = [
        pokemon
        for pokemon in (player.get("bench") or [])
        if isinstance(pokemon, dict)
    ]

    pokemon_in_play = active + bench

    if active:
        active_hp = active[0].get("hp", 0)
        active_pokemon_id = int(active[0].get("id") or 0)
        active_max_hp = active[0].get("maxHp", 0)
    else:
        active_hp = 0
        active_pokemon_id = 0
        active_max_hp = 0

    # Look up the active Pokémon's card attributes.
    card = card_lookup.get(active_pokemon_id, {})

    active_retreat_cost = card.get("retreat_cost", 0)
    active_has_ability = card.get("has_ability", 0)
    active_max_fixed_attack_damage = card.get(
        "max_fixed_attack_damage", 0
    )

    total_hp = sum(
        pokemon.get("hp", 0)
        for pokemon in pokemon_in_play
    )

    total_energy = sum(
        len(pokemon.get("energyCards") or [])
        for pokemon in pokemon_in_play
    )

    active_has_status = int(
        player.get("asleep", False)
        or player.get("burned", False)
        or player.get("confused", False)
        or player.get("paralyzed", False)
        or player.get("poisoned", False)
    )

    return {
        "prizes_remaining": len(player.get("prize") or []),
        "hand_size": player.get("handCount", 0),
        "deck_size": player.get("deckCount", 0),
        "pokemon_in_play": len(pokemon_in_play),
        "active_hp": active_hp,
        "active_pokemon_id": active_pokemon_id,
        "active_max_hp": active_max_hp,
        "active_retreat_cost": active_retreat_cost,
        "active_has_ability": active_has_ability,
        "active_max_fixed_attack_damage": active_max_fixed_attack_damage,
        "total_hp": total_hp,
        "total_energy": total_energy,
        "active_has_status": active_has_status,
    }


def get_winner(replay):
    rewards = replay.get("rewards")

    if rewards == [1, -1]:
        return 1

    if rewards == [-1, 1]:
        return 0

    # Draw, incomplete game, or other unusual result.
    return None


def get_source_date(path):
    for parent in path.parents:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", parent.name):
            return parent.name

    return "unknown"


def get_frames(replay):
    # Prefer the canonical visualization states.
    for step in replay.get("steps", []):
        for player_view in step:
            visualize = player_view.get("visualize")

            if isinstance(visualize, list) and visualize:
                return visualize

    return []


def process_replay(replay, source_date, card_lookup):
    p1_wins = get_winner(replay)

    if p1_wins is None:
        return []

    game_id = replay.get("info", {}).get(
        "EpisodeId",
        replay.get("id")
    )

    frames = get_frames(replay)

    if not frames:
        return []

    rows = []
    seen_turns = set()

    for frame in frames:
        current = frame.get("current")

        if not isinstance(current, dict):
            continue

        turn = current.get("turn", 0)

        if turn < 1:
            continue

        if turn in seen_turns:
            continue

        players = current.get("players", [])

        if len(players) != 2:
            continue

        first_player = current.get("firstPlayer")

        if first_player not in (0, 1):
            continue

        p1 = get_player_features(players[0], card_lookup)
        p2 = get_player_features(players[1], card_lookup)

        row = {
            "game_id": game_id,
            "source_date": source_date,
            "turn": turn,
            "p1_went_first": int(first_player == 0),

            "p1_prizes_remaining": p1["prizes_remaining"],
            "p2_prizes_remaining": p2["prizes_remaining"],

            "p1_hand_size": p1["hand_size"],
            "p2_hand_size": p2["hand_size"],

            "p1_deck_size": p1["deck_size"],
            "p2_deck_size": p2["deck_size"],

            "p1_pokemon_in_play": p1["pokemon_in_play"],
            "p2_pokemon_in_play": p2["pokemon_in_play"],

            "p1_active_hp": p1["active_hp"],
            "p2_active_hp": p2["active_hp"],

            "p1_active_pokemon_id": p1["active_pokemon_id"],
            "p2_active_pokemon_id": p2["active_pokemon_id"],

            "p1_active_max_hp": p1["active_max_hp"],
            "p2_active_max_hp": p2["active_max_hp"],

            "p1_active_retreat_cost": p1["active_retreat_cost"],
            "p2_active_retreat_cost": p2["active_retreat_cost"],

            "p1_active_has_ability": p1["active_has_ability"],
            "p2_active_has_ability": p2["active_has_ability"],

            "p1_active_max_fixed_attack_damage":
                p1["active_max_fixed_attack_damage"],
            "p2_active_max_fixed_attack_damage":
                p2["active_max_fixed_attack_damage"],

            "p1_total_hp": p1["total_hp"],
            "p2_total_hp": p2["total_hp"],

            "p1_total_energy": p1["total_energy"],
            "p2_total_energy": p2["total_energy"],

            "p1_active_has_status": p1["active_has_status"],
            "p2_active_has_status": p2["active_has_status"],

            "p1_wins": p1_wins,
        }

        rows.append(row)
        seen_turns.add(turn)

    return rows


def main():
    card_lookup = load_card_metadata()
    print(f"Loaded metadata for {len(card_lookup)} card IDs.")

    json_files = sorted(INPUT_DIR.rglob("*.json"))
    print(f"Found {len(json_files)} replay files.")

    all_rows = []
    processed_games = 0
    skipped_games = 0

    for path in json_files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                replay = json.load(f)

            source_date = get_source_date(path)
            rows = process_replay(
                replay,
                source_date,
                card_lookup,
            )

            if rows:
                all_rows.extend(rows)
                processed_games += 1
            else:
                print(f"Skipped unusable game: {path}")
                skipped_games += 1

        except (
            json.JSONDecodeError,
            OSError,
            TypeError,
            KeyError,
            ValueError,
        ) as error:
            print(f"Could not process {path}: {error}")
            skipped_games += 1

    if not all_rows:
        print("No usable games were found.")
        return

    # Check whether any active Pokémon IDs lack card metadata.
    active_ids = {
        int(row[column])
        for row in all_rows
        for column in (
            "p1_active_pokemon_id",
            "p2_active_pokemon_id",
        )
        if row[column]
    }

    missing_ids = active_ids - set(card_lookup)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print()
    print(f"Processed games: {processed_games}")
    print(f"Skipped games: {skipped_games}")
    print(f"Total rows: {len(all_rows)}")
    print(f"Unique active Pokémon IDs: {len(active_ids)}")
    print(f"IDs missing card metadata: {len(missing_ids)}")

    if missing_ids:
        print(f"Missing IDs: {sorted(missing_ids)}")

    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
