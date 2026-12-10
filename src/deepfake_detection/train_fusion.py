"""Train/evaluate the spatial + frequency + temporal shared-crop classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from deepfake_detection.data.shared_dataset import SharedFaceCropDataset, collate_shared_videos
from deepfake_detection.models.fusion import SpatialFrequencyTemporalDetector


def run_epoch(model, loader, device, criterion=None, optimizer=None):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all, probabilities = [], []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in loader:
            spatial = batch["spatial_frames"].to(device)
            rgb = batch["rgb_frames"].to(device)
            labels = batch["label"].to(device)
            mask = batch["padding_mask"].to(device)
            logits = model(spatial, rgb, batch["lengths"], mask)
            loss = criterion(logits, labels) if criterion is not None else None
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if loss is not None:
                total_loss += float(loss.detach()) * len(labels)
            labels_all.extend(labels.detach().cpu().tolist())
            probabilities.extend(logits.softmax(dim=-1)[:, 1].detach().cpu().tolist())

    predictions = [int(score >= 0.5) for score in probabilities]
    metrics = {
        "loss": total_loss / max(len(labels_all), 1) if criterion is not None else None,
        "accuracy": accuracy_score(labels_all, predictions),
        "precision": precision_score(labels_all, predictions, zero_division=0),
        "recall": recall_score(labels_all, predictions, zero_division=0),
        "f1": f1_score(labels_all, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels_all, probabilities) if len(set(labels_all)) == 2 else None,
    }
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Directory containing video_manifest.csv and crop_index.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--spatial-checkpoint", type=Path, default=None,
                        help="Optional spatial baseline checkpoint used to initialize the ResNet")
    parser.add_argument("--fine-tune-layer4", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive and learning-rate must be > 0")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = {split: SharedFaceCropDataset(args.dataset_dir, split)
                for split in ("train", "validation", "test")}
    for split, dataset in datasets.items():
        if {int(video["label"]) for video, _ in dataset.records} != {0, 1}:
            raise ValueError(f"Split {split!r} must retain both labels after crop failures")
    loaders = {split: DataLoader(
        dataset, batch_size=args.batch_size, shuffle=(split == "train"),
        num_workers=2, pin_memory=device.type == "cuda", collate_fn=collate_shared_videos,
    ) for split, dataset in datasets.items()}
    train_counts = np.bincount([int(video["label"]) for video, _ in datasets["train"].records], minlength=2)
    weights = len(datasets["train"]) / (2 * np.maximum(train_counts, 1))

    trainable_stages = ("layer4",) if args.fine_tune_layer4 else ()
    model = SpatialFrequencyTemporalDetector(
        pretrained_spatial=not args.no_pretrained,
        trainable_spatial_stages=trainable_stages,
    ).to(device)
    if args.spatial_checkpoint is not None:
        if not args.spatial_checkpoint.is_file():
            parser.error(f"spatial checkpoint does not exist: {args.spatial_checkpoint}")
        spatial_saved = torch.load(args.spatial_checkpoint, map_location=device, weights_only=False)
        state = spatial_saved.get("model_state_dict", {})
        backbone_state = {key.removeprefix("backbone."): value
                          for key, value in state.items() if key.startswith("backbone.")}
        if not backbone_state:
            parser.error("spatial checkpoint contains no backbone.* weights")
        model.spatial.backbone.load_state_dict(backbone_state, strict=True)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                  lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "spatiotemporal_fusion_best.pt"
    best_validation, stale, patience = float("inf"), 0, 3
    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], device, criterion, optimizer)
        validation_metrics = run_epoch(model, loaders["validation"], device, criterion)
        row = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation_metrics["loss"] < best_validation:
            best_validation, stale = validation_metrics["loss"], 0
            torch.save({
                "model_type": "spatial_frequency_temporal",
                "model_state_dict": model.state_dict(),
                "classes": ["real", "fake"], "spatial_feature_dim": 512,
                "frequency_feature_dim": 128, "temporal_hidden_size": 256,
                "temporal_layers": 2, "normalization": "ImageNet",
                "trainable_spatial_stages": list(trainable_stages),
                "seed": args.seed, "dataset_dir": str(args.dataset_dir),
                "initialized_from_spatial_checkpoint": (str(args.spatial_checkpoint)
                                                         if args.spatial_checkpoint else None),
                "epoch": epoch, "validation_metrics": validation_metrics,
            }, checkpoint_path)
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping: validation loss did not improve", flush=True)
                break

    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    test_metrics = run_epoch(model, loaders["test"], device, criterion)
    report = {
        "model_type": "spatial_frequency_temporal",
        "best_epoch": saved["epoch"], "best_validation": saved["validation_metrics"],
        "test": test_metrics, "seed": args.seed, "device": str(device),
        "pretrained_spatial": not args.no_pretrained,
        "fine_tuned_spatial_stages": list(trainable_stages),
        "initialized_from_spatial_checkpoint": (str(args.spatial_checkpoint)
                                                 if args.spatial_checkpoint else None),
        "video_counts_after_crop_filter": {split: len(dataset) for split, dataset in datasets.items()},
        "excluded_no_face_counts": {split: dataset.excluded_video_count for split, dataset in datasets.items()},
    }
    (args.output_dir / "fusion_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "fusion_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Best checkpoint: {checkpoint_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
