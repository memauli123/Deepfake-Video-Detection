"""Create a reproducible, source-group-safe pilot manifest from an FF-C23 CSV.

The input manifest is read-only. The selected videos are sampled within split-
assigned source groups, with balanced labels and an even fake-category target.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = ("video_path", "label", "manipulation", "source_id", "split")
LABEL_NAMES = {0: "REAL", 1: "FAKE"}


def stable_video_id(video_path: str) -> str:
    """Create a deterministic identifier that is independent of branch and split."""
    canonical_path = video_path.strip().replace("\\", "/")
    return hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()[:16]


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read the CSV and reject malformed schemas or rows that cannot be grouped."""
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError("Input manifest has no header row")
        missing_columns = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames))
        if missing_columns:
            raise ValueError(f"Input manifest is missing required columns: {missing_columns}")
        rows = list(reader)
    if not rows:
        raise ValueError("Input manifest contains no video rows")

    missing = Counter()
    seen_paths: set[str] = set()
    seen_video_ids: set[str] = set()
    duplicates = 0
    for number, row in enumerate(rows, start=2):
        for column in REQUIRED_COLUMNS[:-1]:
            if not (row.get(column) or "").strip():
                missing[column] += 1
        path_value = (row.get("video_path") or "").strip()
        if path_value:
            if path_value in seen_paths:
                duplicates += 1
            seen_paths.add(path_value)
        try:
            label = int((row.get("label") or "").strip())
        except ValueError as exc:
            raise ValueError(f"Invalid label at CSV row {number}: {row.get('label')!r}") from exc
        if label not in LABEL_NAMES:
            raise ValueError(f"Expected label 0 or 1 at CSV row {number}, got {label}")
        row["label"] = str(label)
        row["video_path"] = path_value
        row["source_id"] = (row.get("source_id") or "").strip()
        row["manipulation"] = (row.get("manipulation") or "").strip()
        row["split"] = (row.get("split") or "").strip().lower()
        if "video_id" in row and (row.get("video_id") or "").strip():
            video_id = row["video_id"].strip()
            if video_id in seen_video_ids:
                raise ValueError(f"Input manifest has duplicate video_id value: {video_id}")
            seen_video_ids.add(video_id)
            row["video_id"] = video_id
        if label == 0 and row["manipulation"].casefold() != "original":
            raise ValueError(f"REAL video must have manipulation='original': {path_value}")
        if label == 1 and row["manipulation"].casefold() == "original":
            raise ValueError(f"FAKE video cannot have manipulation='original': {path_value}")
    if missing:
        raise ValueError(f"Input manifest has missing required values: {dict(missing)}")
    if duplicates:
        raise ValueError(f"Input manifest has {duplicates} duplicate video_path value(s)")
    return rows


def existing_group_split_is_valid(
    rows: list[dict[str, str]], ratios: dict[str, float], tolerance: float = 0.05
) -> bool:
    """Check group isolation, class presence, and approximate requested ratios."""
    by_group: dict[str, set[str]] = defaultdict(set)
    split_rows: Counter[str] = Counter()
    split_labels: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        by_group[row["source_id"]].add(row["split"])
        split_rows[row["split"]] += 1
        split_labels[row["split"]].add(int(row["label"]))
    if not all(len(splits) == 1 and next(iter(splits)) in SPLITS for splits in by_group.values()):
        return False
    if any(split_rows[split] == 0 or split_labels[split] != {0, 1} for split in SPLITS):
        return False
    total = len(rows)
    return all(abs(split_rows[split] / total - ratios[split]) <= tolerance for split in SPLITS)


def assign_group_splits(
    rows: list[dict[str, str]], ratios: dict[str, float], seed: int
) -> dict[str, str]:
    """Assign whole source groups using a seeded greedy stratification heuristic."""
    group_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        group_rows[row["source_id"]].append(row)

    categories = sorted({row["manipulation"] for row in rows if int(row["label"]) == 1})
    feature_names = ["total", "label:0", "label:1"] + [f"category:{name}" for name in categories]
    group_features: dict[str, Counter[str]] = {}
    totals: Counter[str] = Counter()
    for group_id, members in group_rows.items():
        features: Counter[str] = Counter(total=len(members))
        for row in members:
            features[f"label:{row['label']}"] += 1
            if int(row["label"]) == 1:
                features[f"category:{row['manipulation']}"] += 1
        group_features[group_id] = features
        totals.update(features)

    rng = random.Random(seed)
    tie_break = {group_id: rng.random() for group_id in group_rows}
    ordered_groups = sorted(
        group_rows,
        key=lambda group_id: (-group_features[group_id]["total"], tie_break[group_id], group_id),
    )
    assigned: dict[str, str] = {}
    current = {split: Counter() for split in SPLITS}
    targets = {
        split: {feature: totals[feature] * ratios[split] for feature in feature_names}
        for split in SPLITS
    }

    for group_id in ordered_groups:
        features = group_features[group_id]
        costs: dict[str, float] = {}
        for split in SPLITS:
            cost = 0.0
            for name in feature_names:
                for candidate in SPLITS:
                    value = current[candidate][name] + (features[name] if candidate == split else 0)
                    target = targets[candidate][name]
                    cost += (value - target) ** 2 / max(target, 1.0)
            costs[split] = cost
        chosen = min(SPLITS, key=lambda split: (costs[split], SPLITS.index(split)))
        assigned[group_id] = chosen
        current[chosen].update(features)
    return assigned


def largest_remainder_allocation(
    total: int, capacities: dict[str, int], ratios: dict[str, float], minimum_one: bool = False
) -> dict[str, int]:
    """Allocate an integer total proportionally, respecting available capacity."""
    result = {key: 0 for key in capacities}
    usable = [key for key in capacities if capacities[key] > 0]
    total = min(total, sum(capacities.values()))
    if minimum_one and total >= len(usable):
        for key in usable:
            result[key] = 1
    remaining = total - sum(result.values())
    while remaining > 0:
        eligible = [key for key in usable if result[key] < capacities[key]]
        if not eligible:
            break
        weight_sum = sum(ratios.get(key, 0.0) for key in eligible)
        if weight_sum <= 0:
            weight_sum = float(len(eligible))
            weights = {key: 1.0 for key in eligible}
        else:
            weights = {key: ratios.get(key, 0.0) for key in eligible}
        ideals = {key: remaining * weights[key] / weight_sum for key in eligible}
        floors = {key: min(int(ideals[key]), capacities[key] - result[key]) for key in eligible}
        placed = sum(floors.values())
        for key, count in floors.items():
            result[key] += count
        remaining -= placed
        if remaining == 0:
            break
        ranked = sorted(
            (key for key in eligible if result[key] < capacities[key]),
            key=lambda key: (-(ideals[key] - int(ideals[key])), key),
        )
        if not ranked:
            break
        for key in ranked:
            if remaining == 0:
                break
            if result[key] < capacities[key]:
                result[key] += 1
                remaining -= 1
    return result


def balanced_category_targets(
    target: int, category_capacities: dict[str, int], rng: random.Random
) -> dict[str, int]:
    """Distribute a fake-video target as evenly as possible across categories."""
    result = {category: 0 for category in sorted(category_capacities)}
    target = min(target, sum(category_capacities.values()))
    tie = {category: rng.random() for category in result}
    for _ in range(target):
        available = [name for name in result if result[name] < category_capacities[name]]
        if not available:
            break
        chosen = min(available, key=lambda name: (result[name], tie[name], name))
        result[chosen] += 1
    return result


def count_by_split(rows: Iterable[dict[str, str]], field: str) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    for row in rows:
        if field == "label":
            key = LABEL_NAMES[int(row["label"])]
        else:
            key = row[field]
        counts[row["split"]][key] += 1
    return {split: dict(counts[split]) for split in SPLITS}


def generate_pilot(
    rows: list[dict[str, str]],
    target_real: int = 1000,
    target_fake: int = 1000,
    seed: int = 42,
    ratios: dict[str, float] | None = None,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Select a source-group-safe, balanced pilot and return rows plus summary."""
    if target_real < 0 or target_fake < 0 or target_real + target_fake == 0:
        raise ValueError("Targets must be non-negative and at least one target must be positive")
    ratios = ratios or {"train": 0.70, "validation": 0.15, "test": 0.15}
    if set(ratios) != set(SPLITS) or any(value <= 0 for value in ratios.values()):
        raise ValueError("Ratios must be positive values for train, validation, and test")
    total_ratio = sum(ratios.values())
    ratios = {split: ratios[split] / total_ratio for split in SPLITS}

    preserve = existing_group_split_is_valid(rows, ratios)
    if preserve:
        group_splits = {row["source_id"]: row["split"] for row in rows}
    else:
        group_splits = assign_group_splits(rows, ratios, seed)

    candidates: dict[str, list[dict[str, str]]] = defaultdict(list)
    generated_ids: dict[str, str] = {}
    for row in rows:
        selected = dict(row)
        selected["split"] = group_splits[row["source_id"]]
        video_id = (row.get("video_id") or "").strip() or stable_video_id(row["video_path"])
        if video_id in generated_ids and generated_ids[video_id] != row["video_path"]:
            raise ValueError(f"Generated video_id collision for {row['video_path']} and {generated_ids[video_id]}")
        generated_ids[video_id] = row["video_path"]
        selected["video_id"] = video_id
        candidates[selected["split"]].append(selected)

    rng = random.Random(seed)
    selected_rows: list[dict[str, str]] = []
    class_targets = {0: target_real, 1: target_fake}
    for label, requested in class_targets.items():
        label_candidates = [row for row in rows if int(row["label"]) == label]
        actual_target = min(requested, len(label_candidates))
        if label == 0:
            per_split_capacity = {
                split: sum(int(row["label"]) == 0 for row in candidates[split]) for split in SPLITS
            }
            split_counts = largest_remainder_allocation(
                actual_target, per_split_capacity, ratios, minimum_one=True
            )
            for split, count in split_counts.items():
                pool = [row for row in candidates[split] if int(row["label"]) == 0]
                rng.shuffle(pool)
                selected_rows.extend(pool[:count])
            continue

        categories = sorted({row["manipulation"] for row in label_candidates})
        category_capacities = {
            category: sum(row["manipulation"] == category for row in label_candidates)
            for category in categories
        }
        category_targets = balanced_category_targets(actual_target, category_capacities, rng)
        for category, category_target in category_targets.items():
            per_split_capacity = {
                split: sum(
                    int(row["label"]) == 1 and row["manipulation"] == category
                    for row in candidates[split]
                )
                for split in SPLITS
            }
            split_counts = largest_remainder_allocation(category_target, per_split_capacity, ratios)
            for split, count in split_counts.items():
                pool = [
                    row for row in candidates[split]
                    if int(row["label"]) == 1 and row["manipulation"] == category
                ]
                rng.shuffle(pool)
                selected_rows.extend(pool[:count])

    # Enforce both labels in each split when the available groups and requested
    # targets permit it; otherwise leave the closest feasible sample intact.
    selected_keys = {(row["video_path"], row["split"]) for row in selected_rows}
    for split in SPLITS:
        for label in (0, 1):
            if any(row["split"] == split and int(row["label"]) == label for row in selected_rows):
                continue
            if class_targets[label] == 0:
                continue
            replacements = [
                row for row in candidates[split]
                if int(row["label"]) == label and (row["video_path"], split) not in selected_keys
            ]
            current_class_count = sum(int(row["label"]) == label for row in selected_rows)
            if not replacements:
                continue
            if current_class_count < class_targets[label]:
                candidate = replacements[0]
                selected_rows.append(candidate)
                selected_keys.add((candidate["video_path"], split))
                continue
            # Preserve the global class target by swapping from a split that
            # has more than one sample of this class. Prefer the same fake
            # category when possible so category balance is also retained.
            donor_rows = [
                row for row in selected_rows
                if int(row["label"]) == label and row["split"] != split
            ]
            donor_counts = Counter(row["split"] for row in donor_rows)
            donor_splits = sorted(
                (name for name, count in donor_counts.items() if count > 1),
                key=lambda name: (-donor_counts[name], name),
            )
            swapped = False
            for donor_split in donor_splits:
                for candidate in replacements:
                    compatible_donors = [
                        row for row in donor_rows
                        if row["split"] == donor_split
                        and (label == 0 or row["manipulation"] == candidate["manipulation"])
                    ]
                    if compatible_donors:
                        donor = compatible_donors[0]
                        selected_rows.remove(donor)
                        selected_keys.discard((donor["video_path"], donor["split"]))
                        selected_rows.append(candidate)
                        selected_keys.add((candidate["video_path"], candidate["split"]))
                        swapped = True
                        break
                if swapped:
                    break

    selected_rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["video_path"]))
    group_split_sets: dict[str, set[str]] = defaultdict(set)
    path_counts = Counter(row["video_path"] for row in selected_rows)
    for row in selected_rows:
        group_split_sets[row["source_id"]].add(row["split"])
    crossing = sum(len(splits) > 1 for splits in group_split_sets.values())
    duplicate_count = sum(count - 1 for count in path_counts.values() if count > 1)
    if crossing:
        raise ValueError(f"Generated pilot has source groups crossing splits: {crossing}")
    if duplicate_count:
        raise ValueError(f"Generated pilot has duplicate video paths: {duplicate_count}")

    missing_required = sum(
        not (row.get(column) or "").strip()
        for row in selected_rows
        for column in (*REQUIRED_COLUMNS, "video_id")
    )
    labels = Counter(int(row["label"]) for row in selected_rows)
    categories = Counter(row["manipulation"] for row in selected_rows if int(row["label"]) == 1)
    summary: dict[str, object] = {
        "seed": seed,
        "requested_targets": {"real": target_real, "fake": target_fake},
        "ratios": ratios,
        "split_source": "preserved_existing_group_safe_split" if preserve else "regenerated_by_source_group",
        "total_selected": len(selected_rows),
        "real_count": labels[0],
        "fake_count": labels[1],
        "class_distribution_per_split": count_by_split(selected_rows, "label"),
        "manipulation_category_distribution": dict(sorted(categories.items())),
        "unique_source_groups": len(group_split_sets),
        "source_groups_crossing_splits": crossing,
        "duplicate_video_path_count": duplicate_count,
        "missing_required_value_count": missing_required,
        "source_group_split_counts": dict(
            Counter(next(iter(splits)) for splits in group_split_sets.values())
        ),
    }
    return selected_rows, summary


def write_pilot(
    input_manifest: Path,
    output_manifest: Path,
    target_real: int,
    target_fake: int,
    seed: int,
    ratios: dict[str, float],
) -> dict[str, object]:
    """Create CSV and companion JSON summary without ever replacing the input."""
    input_resolved = input_manifest.resolve()
    output_resolved = output_manifest.resolve()
    summary_path = output_manifest.with_name(f"{output_manifest.stem}_summary.json")
    if input_resolved == output_resolved or input_resolved == summary_path.resolve():
        raise ValueError("Output paths must not overwrite the original input manifest")
    rows = read_manifest(input_manifest)
    pilot, summary = generate_pilot(rows, target_real, target_fake, seed, ratios)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    if "video_id" not in fields:
        fields.insert(1, "video_id")
    with output_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pilot)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def print_summary(summary: dict[str, object]) -> None:
    """Print the required validation counts in a compact, readable form."""
    print(f"Total selected videos: {summary['total_selected']}")
    print(f"REAL: {summary['real_count']}; FAKE: {summary['fake_count']}")
    print("Class distribution per split:")
    for split, counts in summary["class_distribution_per_split"].items():
        print(f"  {split}: {counts}")
    print(f"Manipulation-category distribution: {summary['manipulation_category_distribution']}")
    print(f"Unique source groups: {summary['unique_source_groups']}")
    print(f"Source groups crossing splits: {summary['source_groups_crossing_splits']}")
    print(f"Duplicate video-path count: {summary['duplicate_video_path_count']}")
    print(f"Missing required values: {summary['missing_required_value_count']}")
    print(f"Split source: {summary['split_source']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--target-real", type=int, default=1000)
    parser.add_argument("--target-fake", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ratios = {"train": args.train_ratio, "validation": args.val_ratio, "test": args.test_ratio}
    if any(value <= 0 for value in ratios.values()):
        print("Error: train, validation, and test ratios must be positive", file=sys.stderr)
        return 2
    try:
        summary = write_pilot(
            args.input_manifest, args.output_manifest, args.target_real,
            args.target_fake, args.seed, ratios,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print_summary(summary)
    summary_path = args.output_manifest.with_name(f"{args.output_manifest.stem}_summary.json")
    print(f"Pilot manifest: {args.output_manifest}")
    print(f"Summary JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
