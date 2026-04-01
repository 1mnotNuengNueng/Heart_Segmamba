from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from monai.losses import DiceCELoss
from tqdm import tqdm

from shared_acdc.cardiac_mri_paper_augmentation import PaperAugmentationParams
from .dataset import PreprocessedACDCDataset, create_loader
from .metrics import evaluate_multiclass
from .models import build_model
from .settings import model_run_dir

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def _validate(model, loader, device) -> Dict[str, float]:
    model.eval()
    all_scores: List[float] = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            pred = model(image).argmax(dim=1).cpu().numpy()
            target = label.cpu().numpy()
            for p, t in zip(pred, target):
                metrics = evaluate_multiclass(p, t)
                all_scores.append(float(metrics["mean_dice"]))
    return {"mean_dice": float(sum(all_scores) / max(len(all_scores), 1))}


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_dice: float,
    best_epoch: int,
    history: List[Dict[str, float]],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_mean_dice": best_dice,
            "best_epoch": best_epoch,
            "history": history,
        },
        path,
    )


def _save_history_csv(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_mean_dice"])
        writer.writeheader()
        writer.writerows(history)


def _save_training_plot(history: List[Dict[str, float]], path: Path) -> Optional[str]:
    if plt is None or not history:
        return None

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    val_dice = [float(item["val_mean_dice"]) for item in history]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, train_loss, color="tab:red", label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_dice, color="tab:blue", label="Val Mean Dice")
    ax2.set_ylabel("Val Mean Dice", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    fig.suptitle("Training Curves")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _maybe_resume(
    resume_path: Optional[Path],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float, int, List[Dict[str, float]]]:
    if resume_path is None:
        return 1, -1.0, 0, []

    checkpoint = torch.load(resume_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    best_dice = float(checkpoint.get("best_val_mean_dice", -1.0))
    best_epoch = int(checkpoint.get("best_epoch", 0))
    history = list(checkpoint.get("history", []))
    return start_epoch, best_dice, best_epoch, history


def train_model(
    model_name: str,
    epochs: int = 3,
    batch_size: int = 1,
    lr: float = 1e-4,
    num_workers: int = 0,
    preprocessed_root: Path | None = None,
    use_paper_augmentation: bool = True,
    augmentation_seed: int = 42,
    resume_checkpoint: Path | None = None,
) -> Dict[str, object]:
    run_dir = model_run_dir(model_name)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = preprocessed_root if preprocessed_root else None
    augmentation_params = PaperAugmentationParams()
    train_ds = (
        PreprocessedACDCDataset(
            "train",
            root_dir=dataset_root,
            augment=use_paper_augmentation,
            augmentation_params=augmentation_params,
            seed=augmentation_seed,
        )
        if dataset_root
        else PreprocessedACDCDataset(
            "train",
            augment=use_paper_augmentation,
            augmentation_params=augmentation_params,
            seed=augmentation_seed,
        )
    )
    val_ds = (
        PreprocessedACDCDataset("val", root_dir=dataset_root, augment=False)
        if dataset_root
        else PreprocessedACDCDataset("val", augment=False)
    )
    train_loader = create_loader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = create_loader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = DiceCELoss(to_onehot_y=True, softmax=True)

    start_epoch, best_dice, best_epoch, history = _maybe_resume(
        resume_checkpoint,
        model,
        optimizer,
        device,
    )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"{model_name} epoch {epoch}/{epochs}"):
            image = batch["image"].to(device)
            label = batch["label"].to(device).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        val_metrics = _validate(model, val_loader, device)
        epoch_record = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            "val_mean_dice": val_metrics["mean_dice"],
        }
        history.append(epoch_record)

        _save_checkpoint(
            checkpoint_dir / "last_checkpoint.pt",
            model,
            optimizer,
            epoch,
            best_dice,
            best_epoch,
            history,
        )
        torch.save(model.state_dict(), checkpoint_dir / "last.pt")
        if val_metrics["mean_dice"] > best_dice:
            best_dice = val_metrics["mean_dice"]
            best_epoch = epoch
            _save_checkpoint(
                checkpoint_dir / "best_checkpoint.pt",
                model,
                optimizer,
                epoch,
                best_dice,
                best_epoch,
                history,
            )
            torch.save(model.state_dict(), checkpoint_dir / "best.pt")

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    _save_history_csv(history, run_dir / "history.csv")
    plot_path = _save_training_plot(history, run_dir / "training_curves.png")
    summary = {
        "model": model_name,
        "best_val_mean_dice": best_dice,
        "best_epoch": best_epoch,
        "run_dir": str(run_dir),
        "use_paper_augmentation": use_paper_augmentation,
        "augmentation_seed": augmentation_seed,
        "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        "history_json": str(run_dir / "history.json"),
        "history_csv": str(run_dir / "history.csv"),
        "training_plot": plot_path,
        "best_model_path": str(checkpoint_dir / "best.pt"),
        "best_checkpoint_path": str(checkpoint_dir / "best_checkpoint.pt"),
        "last_model_path": str(checkpoint_dir / "last.pt"),
        "last_checkpoint_path": str(checkpoint_dir / "last_checkpoint.pt"),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["cnn", "transformer", "segmamba"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preprocessed-root", type=Path, default=None)
    parser.add_argument("--disable-paper-augmentation", action="store_true")
    parser.add_argument("--augmentation-seed", type=int, default=42)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            train_model(
                args.model,
                args.epochs,
                args.batch_size,
                args.lr,
                args.num_workers,
                args.preprocessed_root,
                use_paper_augmentation=not args.disable_paper_augmentation,
                augmentation_seed=args.augmentation_seed,
                resume_checkpoint=args.resume_checkpoint,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
