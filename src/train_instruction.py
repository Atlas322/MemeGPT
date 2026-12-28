
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gpt import MemeGPT
from bpe_tokenizer import BPETokenizer

from instruction_dataset import (
    InstructionDataset,
    InstructionCollator,
    IGNORE_INDEX
)


ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# Learning rate schedule
# ==========================================

def get_learning_rate(
    step,
    total_steps,
    warmup_steps,
    max_lr,
    min_lr
):

    if step < warmup_steps:

        return max_lr * (
            (step + 1) / warmup_steps
        )

    progress = (
        (step - warmup_steps)
        / max(1, total_steps - warmup_steps - 1)
    )

    progress = min(1.0, max(0.0, progress))

    cosine = (
        1.0 + math.cos(math.pi * progress)
    ) / 2.0

    return min_lr + (
        max_lr - min_lr
    ) * cosine


# ==========================================
# Validation
# ==========================================

@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:

        supervised = (
            y != IGNORE_INDEX
        ).sum().item()

        x = x.to(device)
        y = y.to(device)

        _, loss = model(x, y)

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite evaluation loss"
            )

        total_loss += loss.item() * supervised
        total_tokens += supervised

    model.train()

    if total_tokens == 0:

        raise RuntimeError(
            "No supervised evaluation tokens"
        )

    return total_loss / total_tokens


# ==========================================
# Checkpoint
# ==========================================

def save_checkpoint(
    path,
    model,
    optimizer,
    tokenizer,
    config,
    training_config,
    epoch,
    global_step,
    val_loss,
    history
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    checkpoint = {
        "model_state_dict": model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "config": config,

        "training_config": training_config,

        "tokenizer_type": "sentencepiece_bpe",

        "tokenizer_proto":
            tokenizer.sp.serialized_model_proto(),

        "pad_id": tokenizer.sp.pad_id(),

        "eos_id":
            tokenizer.sp.piece_to_id("<EOS>"),

        "epoch": epoch,

        "global_step": global_step,

        "val_loss": val_loss,

        "history": history,

        "model_version": "memegpt_v2_small"
    }

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(path)


# ==========================================
# Main training function
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")

    if args.benchmark_steps < 0:
        parser.error("Benchmark steps cannot be negative")

    torch.manual_seed(42)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    batch_size = args.batch_size
    block_size = 192

    max_lr = 3e-4
    min_lr = 3e-5

    patience = 5
    min_delta = 0.001

    print("=" * 60)
    print("MEMEGPT V2 SMALL")
    print("=" * 60)

    print("Device:", device)

    # --------------------------------------
    # Tokenizer
    # --------------------------------------

    tokenizer = BPETokenizer(
        model_path=str(
            ROOT
            / "tokenizers/memegpt_mn_bpe.model"
        )
    )

    # --------------------------------------
    # Datasets
    # --------------------------------------

    train_dataset = InstructionDataset(
        ROOT / "data/processed/train.jsonl",
        tokenizer,
        block_size
    )

    val_dataset = InstructionDataset(
        ROOT / "data/processed/val.jsonl",
        tokenizer,
        block_size
    )

    collator = InstructionCollator(
        pad_id=train_dataset.pad_id
    )

    generator = torch.Generator()
    generator.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0
    )

    # --------------------------------------
    # Model
    # --------------------------------------

    config = {
        "vocab_size": tokenizer.vocab_size,
        "n_embd": 128,
        "num_heads": 4,
        "n_layer": 4,
        "block_size": block_size
    }

    model = MemeGPT(**config).to(device)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    # --------------------------------------
    # Optimizer
    # --------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        weight_decay=0.01
    )

    steps_per_epoch = len(train_loader)

    total_steps = (
        steps_per_epoch * args.epochs
    )

    warmup_steps = max(
        1,
        int(total_steps * 0.05)
    )

    training_config = {
        "epochs": args.epochs,
        "batch_size": batch_size,
        "max_lr": max_lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "patience": patience,
        "min_delta": min_delta,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
        "seed": 42
    }

    print("Parameters:", f"{total_parameters:,}")
    print("Vocabulary:", tokenizer.vocab_size)
    print("Context:", block_size)
    print("Batch size:", batch_size)

    print("Train records:", len(train_dataset))
    print("Val records:", len(val_dataset))

    print(
        "Supervised train tokens:",
        f"{train_dataset.completion_tokens:,}"
    )

    print("Steps per epoch:", steps_per_epoch)
    print("Maximum steps:", total_steps)
    print("Warmup steps:", warmup_steps)

    # --------------------------------------
    # Initial validation
    # --------------------------------------

    if not args.benchmark_steps:

        initial_val_loss = evaluate(
            model,
            val_loader,
            device
        )

        print(
            "Initial validation loss:",
            f"{initial_val_loss:.4f}"
        )

    # --------------------------------------
    # Training state
    # --------------------------------------

    global_step = 0

    best_val_loss = float("inf")
    best_epoch = 0

    early_stop_reference = float("inf")
    no_improvement = 0

    history = []

    processed_tokens = 0
    processed_supervised = 0
    processed_positions = 0

    if device == "mps":
        torch.mps.synchronize()

    start_time = time.perf_counter()

    model.train()

    print("\nTraining started...")

    # ======================================
    # Epoch loop
    # ======================================

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        epoch_loss_sum = 0.0
        epoch_tokens = 0

        # ==================================
        # Batch loop
        # ==================================

        for batch_index, (x, y) in enumerate(
            train_loader,
            start=1
        ):

            supervised = (
                y != IGNORE_INDEX
            ).sum().item()

            real_tokens = (
                x != train_dataset.pad_id
            ).sum().item()

            positions = x.numel()

            x = x.to(device)
            y = y.to(device)

            # Learning rate schedule

            lr = get_learning_rate(
                global_step,
                total_steps,
                warmup_steps,
                max_lr,
                min_lr
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            # Clear gradients

            optimizer.zero_grad(
                set_to_none=True
            )

            # Forward pass

            _, loss = model(x, y)

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    f"Invalid loss at step "
                    f"{global_step}"
                )

            # Backpropagation

            loss.backward()

            # Gradient clipping

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True
                )
            )

            # Update parameters

            optimizer.step()

            global_step += 1

            # Statistics

            epoch_loss_sum += (
                loss.item() * supervised
            )

            epoch_tokens += supervised

            processed_tokens += real_tokens
            processed_supervised += supervised
            processed_positions += positions

            # Batch progress

            if (
                batch_index % 50 == 0
                or batch_index == steps_per_epoch
            ):

                print(
                    f"Epoch {epoch:02d} | "
                    f"Batch {batch_index:03d}/"
                    f"{steps_per_epoch} | "
                    f"Loss {loss.item():.4f} | "
                    f"LR {lr:.7f} | "
                    f"Grad {grad_norm.item():.3f}"
                )

            # ==============================
            # Benchmark mode
            # ==============================

            if (
                args.benchmark_steps > 0
                and global_step >= args.benchmark_steps
            ):

                if device == "mps":
                    torch.mps.synchronize()

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                seconds_per_step = (
                    elapsed / global_step
                )

                print("\n" + "=" * 60)
                print("BENCHMARK COMPLETED")
                print("=" * 60)

                print("Steps:", global_step)
                print("Elapsed:", f"{elapsed:.2f}s")

                print(
                    "Seconds per step:",
                    f"{seconds_per_step:.4f}"
                )

                print(
                    "Real input tokens/sec:",
                    f"{processed_tokens / elapsed:,.0f}"
                )

                print(
                    "Supervised tokens/sec:",
                    f"{processed_supervised / elapsed:,.0f}"
                )

                print(
                    "Estimated epoch seconds:",
                    f"{seconds_per_step * steps_per_epoch:.2f}"
                )

                print(
                    "Estimated full training minutes:",
                    f"{seconds_per_step * total_steps / 60:.2f}"
                )

                print("Checkpoint saved: No")

                return

        # ----------------------------------
        # Benchmark mode never saves weights
        # ----------------------------------

        if args.benchmark_steps:
            continue

        # ----------------------------------
        # Epoch metrics
        # ----------------------------------

        train_loss = (
            epoch_loss_sum / epoch_tokens
        )

        val_loss = evaluate(
            model,
            val_loader,
            device
        )

        if device == "mps":
            torch.mps.synchronize()

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        perplexity = math.exp(val_loss)

        metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_perplexity": perplexity,
            "learning_rate": lr,
            "epoch_seconds": epoch_time
        }

        history.append(metrics)

        print("\n" + "-" * 60)

        print(
            f"Epoch {epoch:02d} | "
            f"Train {train_loss:.4f} | "
            f"Val {val_loss:.4f} | "
            f"PPL {perplexity:.2f} | "
            f"Time {epoch_time:.2f}s"
        )

        # ----------------------------------
        # Save best checkpoint
        # ----------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            save_checkpoint(
                ROOT
                / "checkpoints/memegpt_v2_small_best.pt",
                model,
                optimizer,
                tokenizer,
                config,
                training_config,
                epoch,
                global_step,
                val_loss,
                history
            )

            print("Best checkpoint saved")

        # ----------------------------------
        # Save latest checkpoint
        # ----------------------------------

        save_checkpoint(
            ROOT
            / "checkpoints/memegpt_v2_small_last.pt",
            model,
            optimizer,
            tokenizer,
            config,
            training_config,
            epoch,
            global_step,
            val_loss,
            history
        )

        # ----------------------------------
        # Save training history
        # ----------------------------------

        output_dir = ROOT / "outputs"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        history_path = (
            output_dir
            / "memegpt_v2_small_history.json"
        )

        temporary_history = (
            history_path.with_suffix(".tmp")
        )

        temporary_history.write_text(
            json.dumps(
                history,
                indent=2
            ),
            encoding="utf-8"
        )

        temporary_history.replace(history_path)

        # ----------------------------------
        # Early stopping
        # ----------------------------------

        if val_loss < (
            early_stop_reference - min_delta
        ):

            early_stop_reference = val_loss
            no_improvement = 0

        else:

            no_improvement += 1

            print(
                f"No improvement: "
                f"{no_improvement}/{patience}"
            )

            if no_improvement >= patience:

                print("Early stopping triggered")

                break

        print("-" * 60)

    # ======================================
    # Final summary
    # ======================================

    if device == "mps":
        torch.mps.synchronize()

    elapsed = (
        time.perf_counter() - start_time
    )

    if args.benchmark_steps:

        print(
            "Benchmark ended after available steps:",
            global_step
        )

        print("Checkpoint saved: No")

        return

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Parameters:", f"{total_parameters:,}")
    print("Epochs:", epoch)
    print("Optimizer steps:", global_step)
    print("Best epoch:", best_epoch)

    print(
        "Best validation loss:",
        f"{best_val_loss:.6f}"
    )

    print(
        "Best validation perplexity:",
        f"{math.exp(best_val_loss):.2f}"
    )

    print(
        "Real input tokens:",
        f"{processed_tokens:,}"
    )

    print(
        "Supervised tokens:",
        f"{processed_supervised:,}"
    )

    print(
        "Padding positions:",
        f"{processed_positions - processed_tokens:,}"
    )

    print(
        "Training minutes:",
        f"{elapsed / 60:.2f}"
    )

    print(
        "Average real tokens/sec:",
        f"{processed_tokens / elapsed:,.0f}"
    )


if __name__ == "__main__":
    main()

