#!/usr/bin/env python3

import argparse
import csv
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path


DATES = [
    "2026-08-18",
    "2026-08-19",
    "2026-08-20",
    "2026-08-21",
    "2026-08-22",
]

DATASET_TEMPLATE = "kaggle/pokemon-tcg-ai-battle-episodes-{date}"


def run_command(command, retries=8, retry_delay=60):
    """
    Run a command. If Kaggle rate-limits us (HTTP 429), retry automatically.
    """
    attempt = 0

    while True:
        result = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        if result.returncode == 0:
            return result.stdout

        output = result.stdout or ""
        rate_limited = (
            "429" in output
            or "Too Many Requests" in output
            or "rate limited" in output.lower()
        )

        if rate_limited and attempt < retries:
            attempt += 1
            delay = retry_delay * attempt

            print(
                f"\nKaggle rate limit reached. "
                f"Retrying automatically after {delay} seconds "
                f"(attempt {attempt}/{retries})..."
            )

            time.sleep(delay)
            continue

        print(output)

        raise RuntimeError(
            "Command failed:\n" + " ".join(command)
        )


def check_kaggle():
    try:
        output = run_command(["kaggle", "--version"], retries=0)
        print(output.strip())
    except (FileNotFoundError, RuntimeError):
        print(
            "\nKaggle CLI is not available or is not authenticated.\n"
            "Install it with:\n\n"
            "    python -m pip install kaggle\n\n"
            "Then authenticate with:\n\n"
            "    kaggle auth login\n"
        )
        sys.exit(1)


def download_manifest(dataset, destination):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "manifest.csv"

    # Reuse a manifest we already downloaded.
    if manifest.exists():
        return manifest

    run_command([
        "kaggle",
        "datasets",
        "download",
        dataset,
        "-f",
        "manifest.csv",
        "-p",
        str(destination),
        "--unzip",
        "-q",
        "-o",
    ])

    if not manifest.exists():
        raise FileNotFoundError(
            f"manifest.csv was not downloaded for {dataset}"
        )

    return manifest


def read_manifest(manifest_path):
    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []

    if not rows:
        raise ValueError(f"{manifest_path} is empty")

    return rows, columns


def normalize_column_name(name):
    return "".join(ch.lower() for ch in name if ch.isalnum())


def find_filename_column(columns):
    normalized = {
        normalize_column_name(column): column
        for column in columns
    }

    for name in [
        "filename",
        "file",
        "filepath",
        "replayfile",
        "jsonfile",
        "path",
    ]:
        if name in normalized:
            return normalized[name]

    return None


def find_episode_id_column(columns):
    normalized = {
        normalize_column_name(column): column
        for column in columns
    }

    for name in [
        "episodeid",
        "episode",
        "id",
    ]:
        if name in normalized:
            return normalized[name]

    return None


def get_json_filename(row, filename_column, id_column):
    if filename_column:
        value = str(row.get(filename_column, "")).strip()

        if value:
            if value.endswith(".json"):
                return value
            return value + ".json"

    if id_column:
        value = str(row.get(id_column, "")).strip()

        if value.endswith(".0"):
            value = value[:-2]

        if value:
            return value + ".json"

    return None


def evenly_spread_sample(rows, sample_size, seed):
    """
    Split the entire manifest into sample_size slices and choose one replay
    from each slice, so we do not just take the first N episodes.
    """
    if sample_size >= len(rows):
        return list(rows)

    rng = random.Random(seed)
    selected = []
    n = len(rows)

    for i in range(sample_size):
        start = (i * n) // sample_size
        end = ((i + 1) * n) // sample_size

        if end <= start:
            end = start + 1

        index = rng.randrange(start, min(end, n))
        selected.append(rows[index])

    return selected


def find_existing_file(destination, filename):
    expected = destination / filename

    if expected.exists():
        return expected

    matches = list(destination.rglob(Path(filename).name))

    if matches:
        return matches[0]

    return None


def download_json(
    dataset,
    filename,
    destination,
    delay,
):
    destination.mkdir(parents=True, exist_ok=True)

    # This is what makes the script resumable.
    existing = find_existing_file(destination, filename)

    if existing is not None:
        return existing, False

    run_command([
        "kaggle",
        "datasets",
        "download",
        dataset,
        "-f",
        filename,
        "-p",
        str(destination),
        "--unzip",
        "-q",
        "-o",
    ])

    downloaded = find_existing_file(destination, filename)

    if downloaded is None:
        raise FileNotFoundError(
            f"{filename} was requested from {dataset} but was not found "
            "after download."
        )

    if delay > 0:
        time.sleep(delay)

    return downloaded, True


def make_zip(source_root, output_zip):
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(
        output_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as zf:
        for path in sorted(source_root.rglob("*.json")):
            arcname = path.relative_to(source_root)
            zf.write(path, arcname)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Download an evenly spread sample of Pokémon TCG AI Battle "
            "replays from Aug. 18-22, 2026. Downloads are persistent and "
            "resumable."
        )
    )

    parser.add_argument(
        "--per-day",
        type=int,
        default=100,
        help="Number of replay JSONs per day",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=3345,
        help="Sampling seed",
    )

    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("ptcg_balanced_work"),
        help=(
            "Persistent download folder. Keep this folder until the ZIP "
            "has been created successfully."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ptcg_balanced_replays.zip"),
        help="Output ZIP filename",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help=(
            "Seconds to pause after each successful new JSON download "
            "(default: 1.0)"
        ),
    )

    args = parser.parse_args()

    if args.per_day < 1:
        raise ValueError("--per-day must be at least 1")

    if args.delay < 0:
        raise ValueError("--delay cannot be negative")

    check_kaggle()

    work_root = args.work_dir.resolve()
    replay_root = work_root / "replays"
    manifest_root = work_root / "manifests"

    work_root.mkdir(parents=True, exist_ok=True)

    print(f"\nPersistent work folder: {work_root}")
    print(
        "If the script stops for any reason, run the same command again. "
        "Existing JSONs will be skipped.\n"
    )

    newly_downloaded = 0
    already_present = 0

    for day_index, date in enumerate(DATES):
        dataset = DATASET_TEMPLATE.format(date=date)

        print(f"\n=== {date} ===")
        print(f"Dataset: {dataset}")

        manifest_path = download_manifest(
            dataset,
            manifest_root / date,
        )

        rows, columns = read_manifest(manifest_path)

        filename_column = find_filename_column(columns)
        id_column = find_episode_id_column(columns)

        if not filename_column and not id_column:
            print("Manifest columns:", columns)

            raise ValueError(
                "Could not identify a replay filename or Episode ID "
                f"column in {manifest_path}"
            )

        selected_rows = evenly_spread_sample(
            rows,
            min(args.per_day, len(rows)),
            args.seed + day_index,
        )

        filenames = []

        for row in selected_rows:
            filename = get_json_filename(
                row,
                filename_column,
                id_column,
            )

            if filename:
                filenames.append(filename)

        filenames = list(dict.fromkeys(filenames))

        print(
            f"Manifest rows: {len(rows)} | "
            f"Selected JSONs: {len(filenames)}"
        )

        day_dir = replay_root / date

        for number, filename in enumerate(filenames, start=1):
            existing = find_existing_file(day_dir, filename)

            if existing is not None:
                already_present += 1
                print(
                    f"\r{number}/{len(filenames)} "
                    f"(already downloaded)",
                    end="",
                    flush=True,
                )
                continue

            print(
                f"\rDownloading {number}/{len(filenames)}: "
                f"{filename}",
                end="",
                flush=True,
            )

            _, was_downloaded = download_json(
                dataset,
                filename,
                day_dir,
                args.delay,
            )

            if was_downloaded:
                newly_downloaded += 1

        print()

    json_files = list(replay_root.rglob("*.json"))

    print(f"\nCreating {args.output} from {len(json_files)} JSON files...")
    make_zip(replay_root, args.output)

    size_mb = args.output.stat().st_size / (1024 * 1024)

    print("\nDone.")
    print(f"Newly downloaded this run: {newly_downloaded}")
    print(f"Already present / resumed: {already_present}")
    print(f"Total JSONs in work folder: {len(json_files)}")
    print(f"ZIP: {args.output.resolve()}")
    print(f"ZIP size: {size_mb:.1f} MB")

    print(
        "\nIMPORTANT:\n"
        f"Keep {args.work_dir} until you confirm the ZIP is good.\n"
        "After you have extracted the ZIP into your project's data/raw/ "
        "folder and confirmed everything works, you can delete both the "
        "ZIP and the persistent work folder."
    )


if __name__ == "__main__":
    main()
