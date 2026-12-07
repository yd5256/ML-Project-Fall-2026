"""Audit whether replay snapshots support attack-readiness / knockout features.

Run from repository root:
    python3 src/inspect_pokemon_combat_data.py

Read-only. Inspects up to 8 replays per day; does NOT modify datasets.
"""

import csv
import json
from collections import Counter
from pathlib import Path

REPLAY_DIR = Path("data/raw/expanded_work/replays")
CARD_CSV = Path("data/raw/card_metadata/cards.csv")
PER_DAY = 8


def head(items, n=14):
    return ", ".join(f"{key}({count})" for key, count in items.most_common(n)) or "none"


def first_visualization(replay):
    for step in replay.get("steps", []):
        if not isinstance(step, list):
            continue
        for player_view in step:
            if not isinstance(player_view, dict):
                continue
            frames = player_view.get("visualize")
            if isinstance(frames, list) and frames:
                return frames
    return []


def select_paths():
    paths = []
    for day in sorted(p for p in REPLAY_DIR.iterdir() if p.is_dir()):
        paths.extend(sorted(day.glob("*.json"))[:PER_DAY])
    return paths


def main():
    if not REPLAY_DIR.exists():
        raise FileNotFoundError(f"No replay directory: {REPLAY_DIR}")
    if not CARD_CSV.exists():
        raise FileNotFoundError(f"No original card metadata: {CARD_CSV}")

    paths = select_paths()
    if not paths:
        raise ValueError("No JSON replay files found")

    active_keys = Counter()
    energy_shapes = Counter()
    energy_keys = Counter()
    players_keys = Counter()
    current_keys = Counter()
    active_cards = Counter()
    active_with_energy = Counter()
    samples = []
    energy_samples = []
    observed_snapshots = 0
    skipped = 0

    for path in paths:
        try:
            with path.open(encoding="utf-8") as f:
                replay = json.load(f)
            frames = first_visualization(replay)
        except (OSError, ValueError, TypeError):
            skipped += 1
            continue

        seen_turns = set()
        for frame in frames:
            if not isinstance(frame, dict):
                continue
            current = frame.get("current")
            if not isinstance(current, dict):
                continue
            turn = current.get("turn")
            if not isinstance(turn, int) or turn < 1 or turn in seen_turns:
                continue
            seen_turns.add(turn)
            if len(seen_turns) > 10:
                break
            observed_snapshots += 1
            current_keys.update(current.keys())
            players = current.get("players")
            if not isinstance(players, list):
                continue
            for player in players[:2]:
                if not isinstance(player, dict):
                    continue
                players_keys.update(player.keys())
                active_list = player.get("active") or []
                if not active_list or not isinstance(active_list[0], dict):
                    continue
                active = active_list[0]
                active_keys.update(active.keys())
                card_id = active.get("id")
                if card_id is not None:
                    active_cards[str(card_id)] += 1

                energy = active.get("energyCards") or []
                if not isinstance(energy, list):
                    energy_shapes["not-a-list"] += 1
                    continue
                for attached in energy:
                    energy_shapes[type(attached).__name__] += 1
                    if isinstance(attached, dict):
                        energy_keys.update(attached.keys())
                    if len(energy_samples) < 4 and repr(attached) not in energy_samples:
                        energy_samples.append(repr(attached)[:300])
                if energy and card_id is not None:
                    active_with_energy[str(card_id)] += 1
                if len(samples) < 3 and energy:
                    samples.append({
                        "turn": turn,
                        "pokemon_id": card_id,
                        "hp": active.get("hp"),
                        "maxHp": active.get("maxHp"),
                        "energy_cards_count": len(energy),
                        "status_flags": {k: player.get(k) for k in
                                         ("asleep", "paralyzed", "confused")},
                    })

    print(f"Replay files examined: {len(paths)} (skipped: {skipped})")
    print(f"Unique-turn snapshots examined: {observed_snapshots}")
    print(f"Unique active card IDs: {len(active_cards)}")
    print(f"Active card IDs with attached energy: {len(active_with_energy)}")
    print("\nCurrent-state keys:", head(current_keys))
    print("Player-state keys:", head(players_keys))
    print("Active Pokemon keys:", head(active_keys, 30))
    print("\nAttached energy item types:", dict(energy_shapes))
    print("Attached energy object keys:", head(energy_keys))
    print("Attached energy examples:")
    for example in energy_samples:
        print(" ", example)
    print("\nSample active Pokemon states:")
    for sample in samples:
        print(" ", sample)

    target_ids = list(active_with_energy.keys())[:8]
    if len(target_ids) < 8:
        target_ids.extend(k for k in active_cards if k not in target_ids)
    target_ids = target_ids[:8]
    print("\nCatalog attack costs for observed active Pokemon:")
    rows_shown = Counter()
    with CARD_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            card_id = (row.get("Card ID") or "").strip()
            if card_id not in target_ids or rows_shown[card_id] >= 2:
                continue
            move = (row.get("Move Name") or "").strip()
            if not move or move.startswith("[Ability]"):
                continue
            rows_shown[card_id] += 1
            print(f"  ID {card_id}: {(row.get('Card Name') or '').strip()} "
                  f"| move={move!r} | cost={(row.get('Cost') or '').strip()!r} "
                  f"| damage={(row.get('Damage') or '').strip()!r}")

    print("\nNo datasets were changed. Share this output before implementing combat features.")


if __name__ == "__main__":
    main()
