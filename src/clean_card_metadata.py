"""Build a checked card-feature table from the raw Pokémon TCG card catalog.

Run from the repository root:
    python3 src/clean_card_metadata.py

Keeps the raw cards.csv untouched. Writes:
    data/processed/card_features_clean.csv
    data/processed/card_damage_review.csv

Damage feature: greatest recognized fixed BASE damage for a single target,
not the maximum possible/usable attack damage. Variable attacks are excluded.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path


INPUT_PATH = Path("data/raw/card_metadata/cards.csv")
OUTPUT_PATH = Path("data/processed/card_features_clean.csv")
REVIEW_PATH = Path("data/processed/card_damage_review.csv")

# Recognize only a clear fixed amount dealt to Pokémon. This intentionally
# does NOT parse conditional damage, damage counters, or "N more damage".
EFFECT_DAMAGE_PATTERN = re.compile(
    r"\bthis attack does\s+(\d+)\s+damage\s+to\s+"
    r"(?:\d+|each|the)\b",
    re.IGNORECASE,
)


def normalized(value):
    return (value or "").strip()


def parse_attack_damage(raw_damage, effect):
    """Return (fixed base damage or None, classification)."""
    raw_damage = normalized(raw_damage)
    effect = normalized(effect)

    if re.fullmatch(r"\d+", raw_damage):
        return int(raw_damage), "printed_fixed"

    if raw_damage and raw_damage.lower() != "n/a":
        # E.g., 30×, -120: not reliably fixed damage.
        return None, "variable_or_invalid_damage"

    # Search one sentence at a time so qualifiers in the same sentence
    # ("for each Energy", etc.) invalidate the fixed-damage assumption.
    for sentence in re.split(r"(?<=[.!?])\s+", effect):
        match = EFFECT_DAMAGE_PATTERN.search(sentence)
        if match and not re.search(
            r"\b(for each|per |more damage|if |times)\b",
            sentence, re.IGNORECASE,
        ):
            return int(match.group(1)), "effect_fixed"

    return None, "not_quantified"


def unique_value(rows, key, card_id):
    values = {normalized(row.get(key)) for row in rows}
    values.discard("")
    values.discard("n/a")
    if len(values) > 1:
        raise ValueError(f"Conflicting {key} values for card {card_id}: {values}")
    return next(iter(values)) if values else ""


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing card catalog: {INPUT_PATH}")

    by_card = defaultdict(list)
    with INPUT_PATH.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            stage = normalized(row.get("Stage (Pokémon)/Type (Energy and Trainer)"))
            card_id = normalized(row.get("Card ID"))
            if stage not in {"Basic Pokémon", "Stage 1 Pokémon", "Stage 2 Pokémon"} or not card_id.isdigit():
                continue
            by_card[int(card_id)].append(row)

    cleaned = []
    review = []
    methods = defaultdict(int)

    for card_id, rows in sorted(by_card.items()):
        card_name = unique_value(rows, "Card Name", card_id)
        hp_text = unique_value(rows, "HP", card_id)
        retreat_text = unique_value(rows, "Retreat", card_id)

        if not hp_text.isdigit():
            raise ValueError(f"Unexpected HP for card {card_id}: {hp_text!r}")

        # Empty retreat cost is displayed as zero in this card catalog.
        if not retreat_text:
            retreat_cost = 0
        elif re.fullmatch(r"\d+(?:\.0+)?", retreat_text):
            retreat_cost = int(float(retreat_text))
        else:
            raise ValueError(f"Unexpected retreat cost for card {card_id}: {retreat_text!r}")

        has_ability = 0
        fixed_damage_values = []
        attack_count = 0
        not_quantified_count = 0

        for row in rows:
            move_name = normalized(row.get("Move Name"))
            if move_name.startswith("[Ability]"):
                has_ability = 1
                continue
            if not move_name or move_name.startswith("[") or move_name.lower() == "tera":
                continue

            attack_count += 1
            damage, method = parse_attack_damage(
                row.get("Damage"), row.get("Effect Explanation")
            )
            methods[method] += 1
            if damage is not None:
                fixed_damage_values.append(damage)
            else:
                not_quantified_count += 1
                review.append({
                    "card_id": card_id,
                    "card_name": card_name,
                    "move_name": move_name,
                    "raw_damage": normalized(row.get("Damage")),
                    "reason": method,
                    "effect_explanation": normalized(row.get("Effect Explanation")),
                })

        cleaned.append({
            "card_id": card_id,
            "card_name": card_name,
            "printed_hp": int(hp_text),
            "retreat_cost": retreat_cost,
            "has_ability": has_ability,
            "max_fixed_attack_damage": (
                max(fixed_damage_values) if fixed_damage_values else ""
            ),
            "attack_count": attack_count,
            "unquantified_attack_count": not_quantified_count,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cleaned[0]))
        writer.writeheader()
        writer.writerows(cleaned)

    with REVIEW_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "card_id", "card_name", "move_name", "raw_damage",
            "reason", "effect_explanation",
        ])
        writer.writeheader()
        writer.writerows(review)

    print(f"Pokémon cards cleaned: {len(cleaned)}")
    print(f"Attacks parsed from numeric column: {methods['printed_fixed']}")
    print(f"Fixed-damage attacks recovered from effect text: {methods['effect_fixed']}")
    print(f"Attacks flagged for review: {len(review)}")
    print(f"Cards with no confidently quantified attack: {sum(not x['max_fixed_attack_damage'] and x['max_fixed_attack_damage'] != 0 for x in cleaned)}")
    print(f"Saved cleaned metadata: {OUTPUT_PATH}")
    print(f"Saved review list: {REVIEW_PATH}")

    for card_id in (140, 235, 305, 120, 121, 743):
        card = next((x for x in cleaned if x["card_id"] == card_id), None)
        if card:
            print(f"  {card_id}: {card['card_name']}, damage={card['max_fixed_attack_damage'] or 'unknown'}")


if __name__ == "__main__":
    main()
