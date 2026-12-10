"""Synthetic checks for the source-safe pilot-manifest generator."""

from collections import defaultdict
import csv
import json

from scripts.create_pilot_manifest import generate_pilot, stable_video_id, write_pilot


def synthetic_manifest():
    rows = []
    # Each source group contains one original and one fake. The existing split
    # map is group-safe and has 70/15/15 proportions across 40 groups.
    for group_number in range(40):
        split = "train" if group_number < 28 else "validation" if group_number < 34 else "test"
        category = "FaceSwap" if group_number % 2 == 0 else "Deepfakes"
        source_id = f"source-{group_number:02d}"
        rows.append({
            "video_path": f"original/{group_number:04d}.mp4",
            "label": "0",
            "manipulation": "original",
            "source_id": source_id,
            "split": split,
        })
        rows.append({
            "video_path": f"{category}/fake-{group_number:04d}.mp4",
            "label": "1",
            "manipulation": category,
            "source_id": source_id,
            "split": split,
        })
    return rows


def synthetic_ffc23_manifest():
    categories = [
        "DeepFakeDetection", "Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"
    ]
    rows = []
    # 1,000 source groups mirror the reported inventory: one real and one fake
    # in each category per source group. This is synthetic, not dataset data.
    for group_number in range(1000):
        split = "train" if group_number < 700 else "validation" if group_number < 850 else "test"
        source_id = f"source-{group_number:04d}"
        rows.append({
            "video_path": f"original/{group_number:04d}.mp4",
            "label": "0",
            "manipulation": "original",
            "source_id": source_id,
            "split": split,
        })
        for category in categories:
            rows.append({
                "video_path": f"{category}/fake-{group_number:04d}.mp4",
                "label": "1",
                "manipulation": category,
                "source_id": source_id,
                "split": split,
            })
    return rows


def test_pilot_is_group_safe_and_preserves_valid_splits():
    pilot, summary = generate_pilot(synthetic_manifest(), 20, 20, seed=42)
    group_splits = defaultdict(set)
    for row in pilot:
        group_splits[row["source_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in group_splits.values())
    assert summary["source_groups_crossing_splits"] == 0
    assert summary["split_source"] == "preserved_existing_group_safe_split"
    assert set(row["split"] for row in pilot) == {"train", "validation", "test"}


def test_same_seed_reproduces_identical_rows_and_summary():
    first = generate_pilot(synthetic_manifest(), 20, 20, seed=17)
    second = generate_pilot(synthetic_manifest(), 20, 20, seed=17)
    assert first == second


def test_balances_classes_and_covers_fake_categories():
    pilot, summary = generate_pilot(synthetic_manifest(), 20, 20, seed=42)
    assert summary["real_count"] == 20
    assert summary["fake_count"] == 20
    assert summary["manipulation_category_distribution"] == {"Deepfakes": 10, "FaceSwap": 10}
    for counts in summary["class_distribution_per_split"].values():
        assert counts.get("REAL", 0) > 0
        assert counts.get("FAKE", 0) > 0
    # A selected source group retains the single split from its original row.
    source_to_original_split = {
        row["source_id"]: row["split"] for row in synthetic_manifest() if row["label"] == "0"
    }
    assert all(row["split"] == source_to_original_split[row["source_id"]] for row in pilot)


def test_default_pilot_targets_and_six_category_coverage():
    pilot, summary = generate_pilot(synthetic_ffc23_manifest(), seed=42)
    assert summary["total_selected"] == 2000
    assert summary["real_count"] == 1000
    assert summary["fake_count"] == 1000
    assert set(summary["manipulation_category_distribution"]) == {
        "DeepFakeDetection", "Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"
    }
    category_counts = summary["manipulation_category_distribution"].values()
    assert max(category_counts) - min(category_counts) <= 1
    split_counts = summary["class_distribution_per_split"]
    expected_split_totals = {"train": 1400, "validation": 300, "test": 300}
    for split, expected in expected_split_totals.items():
        assert abs(sum(split_counts[split].values()) - expected) <= 2
        assert abs(split_counts[split]["REAL"] - split_counts[split]["FAKE"]) <= 2
    assert summary["source_groups_crossing_splits"] == 0
    assert len(pilot) == 2000
    assert len({row["video_id"] for row in pilot}) == len(pilot)
    assert all(row["video_id"] == stable_video_id(row["video_path"]) for row in pilot)


def test_reassigns_groups_when_input_split_leaks():
    rows = synthetic_manifest()
    # Make one source group cross splits. The generator must rebuild group-level
    # assignments instead of retaining the invalid split values.
    rows[1]["split"] = "test" if rows[0]["split"] != "test" else "train"
    pilot, summary = generate_pilot(rows, 20, 20, seed=4)
    assert summary["split_source"] == "regenerated_by_source_group"
    splits_by_source = defaultdict(set)
    for row in pilot:
        splits_by_source[row["source_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in splits_by_source.values())
    assert summary["source_groups_crossing_splits"] == 0


def test_writes_separate_manifest_and_json_without_changing_input(tmp_path):
    input_path = tmp_path / "full_manifest.csv"
    output_path = tmp_path / "pilot_manifest.csv"
    rows = synthetic_manifest()
    fieldnames = list(rows[0])
    with input_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    original_bytes = input_path.read_bytes()

    summary = write_pilot(
        input_path, output_path, 20, 20, 42,
        {"train": 0.70, "validation": 0.15, "test": 0.15},
    )

    summary_path = tmp_path / "pilot_manifest_summary.json"
    assert input_path.read_bytes() == original_bytes
    assert output_path.is_file()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    with output_path.open(newline="", encoding="utf-8") as stream:
        output_rows = list(csv.DictReader(stream))
    assert len(output_rows) == 40
