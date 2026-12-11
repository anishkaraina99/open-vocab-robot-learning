
import os
import sys
import json
import argparse
from pathlib import Path
import random

import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/policies"))

from dataset_libero import LIBERODataset
from lc_model import LanguageConditionedPolicy
from encode_text_embeddings import encode_instructions


def get_instruction(task_name):
    """Convert LIBERO task filename into a natural-language instruction."""
    instruction = task_name.replace("_", " ")
    return instruction.capitalize() + "."


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)

    parser.add_argument(
        "--dataset-dir",
        type=str,
        required=True,
        help="Path to the LIBERO object dataset."
        )

    parser.add_argument(
        "--splits",
        type=str,
        required=True,
        help="Path to the dataset split JSON."
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="lc_baseline"
    )

    parser.add_argument(
        "--use-validation",
        action="store_true",
        help="Use validation data for checkpoint selection."
    )

    parser.add_argument("--dataset-dir", default=DATASET)
    args = parser.parse_args()

    # --------------------------------------------------
    # 1. Reproducibility
    # --------------------------------------------------

    seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Device
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Training device:", device)
    print("Validation enabled:", args.use_validation)

    # --------------------------------------------------
    # 2. Paths
    # --------------------------------------------------

    dataset_dir = args.dataset_dir

    splits_path = args.splits

    if not os.path.exists(splits_path):
        raise FileNotFoundError(
            f"Split configuration not found: {splits_path}"
        )

    # Derive normalization statistics path from split filename.
    stats_path = (
        os.path.splitext(splits_path)[0]
        + "_robot_state_stats.json"
    )

    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Robot-state statistics not found: {stats_path}"
        )

    # Use split filename to identify the configuration.
    config_name = os.path.splitext(
        os.path.basename(splits_path)
    )[0]

    run_name = args.run_name

    checkpoint_dir = os.path.join(
        "checkpoints", run_name
    )

    results_dir = os.path.join(
        "results", run_name
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir, "best.pt"
    )

    # --------------------------------------------------
    # 3. Load split manifest
    # --------------------------------------------------

    with open(splits_path, "r") as f:
        splits = json.load(f)

    for split in ["train", "test"]:
        if split not in splits:
            raise ValueError(
                f"Split configuration is missing '{split}'."
            )

    if args.use_validation and "val" not in splits:
        raise ValueError(
            "Validation was enabled, but the split "
            "configuration has no 'val' entry."
        )

    # --------------------------------------------------
    # 4. Load training dataset
    # --------------------------------------------------

    train_dataset = LIBERODataset(
        dataset_dir,
        splits_path,
        split="train",
    )

    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )

    print("Training samples:", len(train_dataset))

    # --------------------------------------------------
    # 5. Optionally load validation dataset
    # --------------------------------------------------

    val_dataset = None
    val_loader = None

    if args.use_validation:

        val_dataset = LIBERODataset(
            dataset_dir,
            splits_path,
            split="val",
        )

        if len(val_dataset) == 0:
            raise ValueError(
                "Validation was enabled, but the validation "
                "dataset is empty. Check your split JSON."
            )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
        )

        print("Validation samples:", len(val_dataset))

    else:
        print("Validation dataset not loaded.")

    # --------------------------------------------------
    # 6. Load robot-state normalization statistics
    # --------------------------------------------------

    with open(stats_path, "r") as f:
        stats = json.load(f)

    # --------------------------------------------------
    # 7. Get task names from split manifest
    # --------------------------------------------------

    relevant_splits = ["train", "test"]

    if args.use_validation:
        relevant_splits.append("val")

    task_names = sorted({
        demo_path.split("/", 1)[0]
        for split in relevant_splits
        for demo_path in splits[split]
    })

    # --------------------------------------------------
    # 8. Precompute CLIP instruction embeddings
    # --------------------------------------------------

    print("Encoding task instructions with CLIP...")

    instructions = [
        get_instruction(task_name)
        for task_name in task_names
    ]

    embeddings = encode_instructions(instructions)

    language_embeddings = {
        task_name: embedding.cpu()
        for task_name, embedding in zip(task_names, embeddings)
    }

    print(
        "Encoded",
        len(language_embeddings),
        "task instructions"
    )

    # --------------------------------------------------
    # 9. Initialize policy
    # --------------------------------------------------

    model = LanguageConditionedPolicy(
        robot_state_dim=9,
        language_dim=512,
        action_dim=7,
        pretrained=True,
    ).to(device)

    model.set_state_normalization(
        stats["mean"],
        stats["std"],
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    criterion = nn.MSELoss()

    # --------------------------------------------------
    # 10. Save experiment configuration
    # --------------------------------------------------

    config = {
        "run_name": run_name,
        "split_config": splits_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": seed,
        "device": str(device),
        "visual_encoder": "ResNet18",
        "language_encoder": "CLIP ViT-B/32",
        "language_dim": 512,
        "pretrained": True,
        "max_batches": args.max_batches,
        "train_samples": len(train_dataset),
        "val_samples": (
            len(val_dataset) if args.use_validation else 0
        ),
        "use_validation": args.use_validation,
        "checkpoint_selection": (
            "lowest_validation_loss"
            if args.use_validation
            else "final_epoch"
        ),
        "tasks": task_names,
    }

    with open(
        os.path.join(results_dir, "config.json"), "w"
    ) as f:
        json.dump(config, f, indent=2)

    history = []
    best_val = float("inf")

    # --------------------------------------------------
    # 11. Training loop
    # --------------------------------------------------

    for epoch in range(args.epochs):

        model.train()

        train_loss = 0.0
        train_count = 0

        for batch_idx, batch in enumerate(train_loader):

            if (
                args.max_batches is not None
                and batch_idx >= args.max_batches
            ):
                break

            images = batch["image"].to(device)
            states = batch["robot_state"].to(device)
            actions = batch["action"].to(device)

            language = torch.stack([
                language_embeddings[task_name]
                for task_name in batch["task_name"]
            ]).to(device)

            predicted = model(images, states, language)

            loss = criterion(predicted, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            n = images.shape[0]

            train_loss += loss.item() * n
            train_count += n

        if train_count == 0:
            raise ValueError(
                "No training batches were processed. "
                "Check --max-batches and the training dataset."
            )

        avg_train = train_loss / train_count

        # --------------------------------------------------
        # 12. Optional validation
        # --------------------------------------------------

        avg_val = None

        if args.use_validation:

            model.eval()

            val_loss = 0.0
            val_count = 0

            with torch.no_grad():

                for batch_idx, batch in enumerate(val_loader):

                    if (
                        args.max_batches is not None
                        and batch_idx >= args.max_batches
                    ):
                        break

                    images = batch["image"].to(device)
                    states = batch["robot_state"].to(device)
                    actions = batch["action"].to(device)

                    language = torch.stack([
                        language_embeddings[task_name]
                        for task_name in batch["task_name"]
                    ]).to(device)

                    predicted = model(images, states, language)

                    loss = criterion(predicted, actions)

                    n = images.shape[0]

                    val_loss += loss.item() * n
                    val_count += n

            if val_count == 0:
                raise ValueError(
                    "No validation batches were processed."
                )

            avg_val = val_loss / val_count

            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"Train MSE: {avg_train:.6f} | "
                f"Val MSE: {avg_val:.6f}",
                flush=True,
            )

        else:

            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"Train MSE: {avg_train:.6f}",
                flush=True,
            )

        # --------------------------------------------------
        # 13. Record training history
        # --------------------------------------------------

        history.append({
            "epoch": epoch + 1,
            "train_mse": avg_train,
            "val_mse": avg_val,
        })

        # --------------------------------------------------
        # 14. Checkpoint selection
        # --------------------------------------------------

        if args.use_validation:

            # Save checkpoint with lowest validation MSE.
            if avg_val < best_val:

                best_val = avg_val

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch + 1,
                        "val_mse": avg_val,
                        "config": config,
                    },
                    checkpoint_path,
                )

                print(
                    f"  Saved new best checkpoint "
                    f"(Val MSE: {best_val:.6f})",
                    flush=True,
                )

        else:

            # Without validation, save the final epoch.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "val_mse": None,
                    "config": config,
                },
                checkpoint_path,
            )

        # --------------------------------------------------
        # 15. Save training history
        # --------------------------------------------------

        with open(
            os.path.join(results_dir, "history.json"), "w"
        ) as f:
            json.dump(history, f, indent=2)

    # --------------------------------------------------
    # 16. Cleanup
    # --------------------------------------------------

    train_dataset.close()

    if val_dataset is not None:
        val_dataset.close()

    print("\nTraining complete!")

    if args.use_validation:
        print("Best validation MSE:", best_val)
    else:
        print("Checkpoint selected from final epoch:", args.epochs)

    print("Checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()
