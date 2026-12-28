
import argparse
import json
import math
import time

from dataclasses import asdict
from pathlib import Path

import torch

from gpt_v3 import GPT, GPTConfig

from pretrain_dataset import (
    PretrainDataset,
    create_dataloader,
    sha256_file
)


ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (
    ROOT / "tokenizers/v3/memegpt_v3_8192.model"
)

MODEL_SIZES = {
    "small": {
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4
    },

    "medium": {
        "n_embd": 192,
        "n_head": 6,
        "n_layer": 6
    },

    "large": {
        "n_embd": 256,
        "n_head": 8,
        "n_layer": 6
    }
}


def synchronize(device):

    if device == "mps":
        torch.mps.synchronize()


# ==========================================
# Learning rate schedule
# ==========================================

def get_lr(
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
        / max(
            1,
            total_steps - warmup_steps - 1
        )
    )

    progress = min(
        1.0,
        max(0.0, progress)
    )

    cosine = (
        1 + math.cos(math.pi * progress)
    ) / 2

    return min_lr + (
        max_lr - min_lr
    ) * cosine


# ==========================================
# Optimizer
# ==========================================

def create_optimizer(model, learning_rate):

    decay = []
    no_decay = []

    for name, parameter in (
        model.named_parameters()
    ):

        if not parameter.requires_grad:
            continue

        if parameter.dim() >= 2:

            decay.append(parameter)

        else:

            no_decay.append(parameter)

    groups = [
        {
            "params": decay,
            "weight_decay": 0.1
        },
        {
            "params": no_decay,
            "weight_decay": 0.0
        }
    ]

    optimizer = torch.optim.AdamW(
        groups,
        lr=learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8
    )

    print(
        "Decay parameters:",
        f"{sum(p.numel() for p in decay):,}"
    )

    print(
        "No-decay parameters:",
        f"{sum(p.numel() for p in no_decay):,}"
    )

    return optimizer


# ==========================================
# Evaluation
# ==========================================

@torch.no_grad()
def evaluate(model, loader, device):

    was_training = model.training

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:

        tokens = y.numel()

        x = x.to(device)
        y = y.to(device)

        _, loss = model(x, y)

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite validation loss"
            )

        total_loss += (
            loss.item() * tokens
        )

        total_tokens += tokens

    model.train(was_training)

    return total_loss / total_tokens


# ==========================================
# Atomic checkpoint saving
# ==========================================

def atomic_save(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    torch.save(data, temporary)

    temporary.replace(path)


def atomic_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    temporary.replace(path)


# ==========================================
# Random state
# ==========================================

def get_rng_state(device):

    state = {
        "cpu": torch.get_rng_state()
    }

    if device == "mps":

        state["mps"] = (
            torch.mps.get_rng_state()
        )

    return state


def restore_rng_state(state, device):

    torch.set_rng_state(
        state["cpu"].cpu()
    )

    if device == "mps":

        if "mps" not in state:

            raise ValueError(
                "Checkpoint has no MPS RNG state"
            )

        torch.mps.set_rng_state(
            state["mps"].cpu()
        )


# ==========================================
# Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--size",
        choices=MODEL_SIZES.keys(),
        default="small"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--grad-accum",
        type=int,
        default=2
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--run-name",
        default=None
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.grad_accum
    ) < 1:

        parser.error(
            "Training arguments must be positive"
        )

    if args.lr <= 0:
        parser.error("LR must be positive")

    if args.benchmark_steps < 0:
        parser.error("Invalid benchmark steps")

    if args.resume and args.benchmark_steps:

        parser.error(
            "Resume and benchmark are incompatible"
        )

    seed = 42

    torch.manual_seed(seed)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    block_size = 256

    run_name = (
        args.run_name
        or f"memegpt_v3_base_{args.size}"
    )

    if Path(run_name).name != run_name:

        parser.error("Invalid run name")

    checkpoint_dir = (
        ROOT / "checkpoints/v3" / run_name
    )

    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"

    history_path = (
        checkpoint_dir / "history.json"
    )

    if not args.benchmark_steps:

        if args.resume:

            if not last_path.is_file():

                raise FileNotFoundError(last_path)

        elif best_path.exists() or last_path.exists():

            raise FileExistsError(
                "Run already exists. Use --resume "
                "or a different --run-name."
            )

    print("=" * 60)
    print("MEMEGPT V3 MONGOLIAN PRETRAINING")
    print("=" * 60)

    print("Device:", device)
    print("Model size:", args.size)
    print("Run name:", run_name)

    # ======================================
    # Dataset
    # ======================================

    train_dataset = PretrainDataset(
        split="train",
        block_size=block_size
    )

    val_dataset = PretrainDataset(
        split="val",
        block_size=block_size
    )

    tokenizer_hash = sha256_file(
        TOKENIZER_PATH
    )

    if tokenizer_hash != (
        train_dataset.metadata[
            "tokenizer_sha256"
        ]
    ):

        raise ValueError(
            "Tokenizer checksum mismatch"
        )

    dataset_fingerprint = {
        "train": train_dataset.split_metadata[
            "binary_sha256"
        ],

        "val": val_dataset.split_metadata[
            "binary_sha256"
        ],

        "tokenizer": tokenizer_hash
    }

    val_loader = create_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    micro_steps = math.ceil(
        len(train_dataset)
        / args.batch_size
    )

    steps_per_epoch = math.ceil(
        micro_steps / args.grad_accum
    )

    total_steps = (
        steps_per_epoch * args.epochs
    )

    warmup_steps = max(
        1,
        int(total_steps * 0.05)
    )

    # ======================================
    # Model
    # ======================================

    config = GPTConfig(
        vocab_size=train_dataset.vocab_size,
        block_size=block_size,
        dropout=0.1,
        tie_weights=True,
        **MODEL_SIZES[args.size]
    )

    model = GPT(config).to(device)

    optimizer = create_optimizer(
        model,
        args.lr
    )

    training_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_lr": args.lr,
        "min_lr": args.lr * 0.1,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "patience": 3,
        "min_delta": 0.001,
        "seed": seed,
        "device": device
    }

    print(
        "Parameters:",
        f"{model.count_parameters():,}"
    )

    print("Vocabulary:", config.vocab_size)
    print("Context:", block_size)

    print("Micro batch:", args.batch_size)

    print(
        "Effective batch:",
        args.batch_size * args.grad_accum
    )

    print(
        "Targets per epoch:",
        f"{train_dataset.usable_tokens:,}"
    )

    print("Micro steps per epoch:", micro_steps)
    print("Optimizer steps per epoch:", steps_per_epoch)
    print("Maximum optimizer steps:", total_steps)
    print("Warmup steps:", warmup_steps)

    # ======================================
    # Training state
    # ======================================

    start_epoch = 1
    global_step = 0

    best_val_loss = float("inf")
    best_epoch = 0

    early_stop_reference = float("inf")
    no_improvement = 0

    history = []

    processed_tokens = 0
    previous_seconds = 0.0

    # ======================================
    # Resume
    # ======================================

    if args.resume:

        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["config"] != asdict(config):

            raise ValueError(
                "Model configuration mismatch"
            )

        if checkpoint["training_config"] != (
            training_config
        ):

            raise ValueError(
                "Training configuration mismatch"
            )

        if checkpoint["dataset_fingerprint"] != (
            dataset_fingerprint
        ):

            raise ValueError(
                "Dataset fingerprint mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        global_step = checkpoint["global_step"]

        best_val_loss = checkpoint["best_val_loss"]
        best_epoch = checkpoint["best_epoch"]

        early_stop_reference = (
            checkpoint["early_stop_reference"]
        )

        no_improvement = (
            checkpoint["no_improvement"]
        )

        history = checkpoint["history"]

        processed_tokens = (
            checkpoint["processed_tokens"]
        )

        previous_seconds = (
            checkpoint["training_seconds"]
        )

        restore_rng_state(
            checkpoint["rng_state"],
            device
        )

        if (
            start_epoch > args.epochs
            or no_improvement >= training_config["patience"]
        ):

            print("Training already completed.")

            return

        print(
            "\nResuming from epoch:",
            start_epoch
        )

        print("Global step:", global_step)

    elif not args.benchmark_steps:

        initial_loss = evaluate(
            model,
            val_loader,
            device
        )

        print(
            "\nInitial validation loss:",
            f"{initial_loss:.6f}"
        )

    # ======================================
    # Training loop
    # ======================================

    synchronize(device)

    start_time = time.perf_counter()

    session_tokens = 0

    model.train()

    print("\nTraining started...")

    for epoch in range(
        start_epoch,
        args.epochs + 1
    ):

        epoch_start = time.perf_counter()

        # Epoch-specific deterministic shuffle.
        # Resume does not need to replay
        # previous DataLoader permutations.

        train_loader = create_dataloader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            seed=seed + epoch
        )

        epoch_loss_sum = 0.0
        epoch_tokens = 0

        accumulated_tokens = 0
        accumulated_loss = 0.0

        optimizer.zero_grad(
            set_to_none=True
        )

        for batch_index, (x, y) in enumerate(
            train_loader,
            start=1
        ):

            tokens = y.numel()

            x = x.to(device)
            y = y.to(device)

            # Forward pass.

            _, loss = model(x, y)

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    f"Invalid loss at step {global_step}"
                )

            # Convert mean loss to summed loss.
            # Normalize gradients by actual token
            # count before the optimizer update.

            (loss * tokens).backward()

            accumulated_tokens += tokens

            accumulated_loss += (
                loss.item() * tokens
            )

            epoch_loss_sum += (
                loss.item() * tokens
            )

            epoch_tokens += tokens

            processed_tokens += tokens
            session_tokens += tokens

            should_update = (
                batch_index % args.grad_accum == 0
                or batch_index == len(train_loader)
            )

            if not should_update:
                continue

            # Normalize accumulated gradients.

            for parameter in model.parameters():

                if parameter.grad is not None:

                    parameter.grad.div_(
                        accumulated_tokens
                    )

            # Learning rate schedule.

            lr = get_lr(
                global_step,
                total_steps,
                warmup_steps,
                args.lr,
                args.lr * 0.1
            )

            for group in optimizer.param_groups:

                group["lr"] = lr

            # Gradient clipping.

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True
                )
            )

            optimizer.step()

            optimizer.zero_grad(
                set_to_none=True
            )

            global_step += 1

            update_loss = (
                accumulated_loss
                / accumulated_tokens
            )

            accumulated_tokens = 0
            accumulated_loss = 0.0

            if global_step % 50 == 0:

                synchronize(device)

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                print(
                    f"Epoch {epoch:02d} | "
                    f"Step {global_step:05d} | "
                    f"Loss {update_loss:.4f} | "
                    f"LR {lr:.7f} | "
                    f"Grad {grad_norm.item():.3f} | "
                    f"Speed {session_tokens / elapsed:,.0f} tok/s"
                )

            # ==============================
            # Benchmark mode
            # ==============================

            if (
                args.benchmark_steps
                and global_step >= args.benchmark_steps
            ):

                synchronize(device)

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                speed = session_tokens / elapsed

                print("\n" + "=" * 60)
                print("BENCHMARK COMPLETED")
                print("=" * 60)

                print("Model:", args.size)

                print(
                    "Parameters:",
                    f"{model.count_parameters():,}"
                )

                print("Optimizer steps:", global_step)

                print(
                    "Processed tokens:",
                    f"{session_tokens:,}"
                )

                print(
                    "Elapsed:",
                    f"{elapsed:.2f}s"
                )

                print(
                    "Tokens/sec:",
                    f"{speed:,.0f}"
                )

                print(
                    "Estimated epoch seconds:",
                    f"{train_dataset.usable_tokens / speed:.2f}"
                )

                print(
                    "Estimated training minutes:",
                    f"{train_dataset.usable_tokens * args.epochs / speed / 60:.2f}"
                )

                if device == "mps":

                    print(
                        "MPS allocated memory MiB:",
                        round(
                            torch.mps.current_allocated_memory()
                            / 1024**2,
                            2
                        )
                    )

                    print(
                        "MPS driver memory MiB:",
                        round(
                            torch.mps.driver_allocated_memory()
                            / 1024**2,
                            2
                        )
                    )

                print("Checkpoint saved: No")

                return

        if args.benchmark_steps:
            continue

        # ==================================
        # Epoch evaluation
        # ==================================

        train_loss = (
            epoch_loss_sum / epoch_tokens
        )

        val_loss = evaluate(
            model,
            val_loader,
            device
        )

        synchronize(device)

        epoch_seconds = (
            time.perf_counter()
            - epoch_start
        )

        is_best = val_loss < best_val_loss

        if is_best:

            best_val_loss = val_loss
            best_epoch = epoch

        # Update early stopping state BEFORE
        # saving checkpoint.

        if val_loss < (
            early_stop_reference
            - training_config["min_delta"]
        ):

            early_stop_reference = val_loss
            no_improvement = 0

        else:

            no_improvement += 1

        metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_perplexity": math.exp(val_loss),
            "learning_rate": lr,
            "epoch_seconds": epoch_seconds,
            "processed_tokens": processed_tokens
        }

        history.append(metrics)

        print("\n" + "-" * 60)

        print(
            f"Epoch {epoch:02d} | "
            f"Train {train_loss:.4f} | "
            f"Val {val_loss:.4f} | "
            f"PPL {math.exp(val_loss):.2f} | "
            f"Time {epoch_seconds:.2f}s"
        )

        # ==================================
        # Checkpoint
        # ==================================

        checkpoint = {
            "model_version": "memegpt_v3_base",

            "config": asdict(config),

            "training_config": training_config,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "tokenizer_proto":
                TOKENIZER_PATH.read_bytes(),

            "dataset_fingerprint":
                dataset_fingerprint,

            "epoch": epoch,

            "global_step": global_step,

            "val_loss": val_loss,

            "best_val_loss": best_val_loss,

            "best_epoch": best_epoch,

            "early_stop_reference":
                early_stop_reference,

            "no_improvement": no_improvement,

            "history": history,

            "rng_state": get_rng_state(device),

            "processed_tokens":
                processed_tokens,

            "training_seconds":
                previous_seconds
                + time.perf_counter()
                - start_time
        }

        if is_best:

            atomic_save(
                checkpoint,
                best_path
            )

            print("Best checkpoint saved")

        atomic_save(
            checkpoint,
            last_path
        )

        atomic_json(
            history,
            history_path
        )

        print("Latest checkpoint saved")

        print(
            "Early stopping:",
            f"{no_improvement}/"
            f"{training_config['patience']}"
        )

        print("-" * 60)

        if no_improvement >= (
            training_config["patience"]
        ):

            print("Early stopping triggered")

            break

    synchronize(device)

    elapsed = (
        time.perf_counter()
        - start_time
    )

    if args.benchmark_steps:

        print("Benchmark ended.")
        print("Checkpoint saved: No")

        return

    print("\n" + "=" * 60)
    print("PRETRAINING COMPLETED")
    print("=" * 60)

    print("Model:", args.size)

    print(
        "Parameters:",
        f"{model.count_parameters():,}"
    )

    print("Final epoch:", epoch)
    print("Best epoch:", best_epoch)

    print(
        "Best validation loss:",
        f"{best_val_loss:.6f}"
    )

    print(
        "Best validation perplexity:",
        f"{math.exp(best_val_loss):.2f}"
    )

    print("Optimizer steps:", global_step)

    print(
        "Processed tokens:",
        f"{processed_tokens:,}"
    )

    print(
        "Session minutes:",
        f"{elapsed / 60:.2f}"
    )

    print(
        "Total training minutes:",
        f"{(previous_seconds + elapsed) / 60:.2f}"
    )

    print(
        "Session tokens/sec:",
        f"{session_tokens / elapsed:,.0f}"
    )

    print("Best checkpoint:", best_path)


if __name__ == "__main__":
    main()

