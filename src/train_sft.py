
import argparse
import hashlib
import json
import math
import time

from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gpt_v3 import GPT, GPTConfig
from bpe_tokenizer import BPETokenizer

from instruction_dataset import (
    InstructionDataset,
    InstructionCollator,
    IGNORE_INDEX
)

from train_pretrain import (
    get_lr,
    atomic_save,
    atomic_json,
    get_rng_state,
    restore_rng_state,
    synchronize
)

from pretrain_dataset import sha256_file


ROOT = Path(__file__).resolve().parents[1]

BASE_CHECKPOINT = (
    ROOT
    / "checkpoints/v3"
    / "memegpt_v3_base_small"
    / "best.pt"
)

TOKENIZER_PATH = (
    ROOT
    / "tokenizers/v3"
    / "memegpt_v3_8192.model"
)

DATA_DIR = ROOT / "data/processed"

SEED = 42


# ==========================================
# DataLoader
# ==========================================

def create_loader(
    dataset,
    batch_size,
    shuffle=False,
    seed=SEED
):

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=InstructionCollator(
            dataset.pad_id
        ),
        num_workers=0,
        drop_last=False,
        pin_memory=False
    )


# ==========================================
# Optimizer
# ==========================================

def create_optimizer(model, lr):

    decay = []
    no_decay = []

    for parameter in model.parameters():

        if not parameter.requires_grad:
            continue

        if parameter.dim() >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)

    return torch.optim.AdamW(
        [
            {
                "params": decay,
                "weight_decay": 0.01
            },
            {
                "params": no_decay,
                "weight_decay": 0.0
            }
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8
    )


# ==========================================
# Validation
# ==========================================

@torch.inference_mode()
def evaluate(model, loader, device):

    was_training = model.training
    model.eval()

    loss_sum = 0.0
    total_tokens = 0

    correct_top1 = 0
    correct_top5 = 0

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        valid = y != IGNORE_INDEX

        count = valid.sum().item()

        if count == 0:
            continue

        logits, loss = model(x, y)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss"
            )

        loss_sum += loss.item() * count
        total_tokens += count

        predictions = logits[valid]
        targets = y[valid]

        correct_top1 += (
            predictions.argmax(dim=-1)
            == targets
        ).sum().item()

        top5 = predictions.topk(
            5,
            dim=-1
        ).indices

        correct_top5 += (
            top5 == targets.unsqueeze(-1)
        ).any(dim=-1).sum().item()

    model.train(was_training)

    if total_tokens == 0:
        raise RuntimeError(
            "No validation targets"
        )

    loss = loss_sum / total_tokens

    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "supervised_tokens": total_tokens,

        "top1_accuracy_percent":
            correct_top1 / total_tokens * 100,

        "top5_accuracy_percent":
            correct_top5 / total_tokens * 100
    }


# ==========================================
# Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--init",
        choices=["pretrained", "scratch"],
        default="pretrained"
    )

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
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED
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
        args.patience
    ) < 1:

        parser.error(
            "Training arguments must be positive"
        )

    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Invalid learning rate")

    if args.benchmark_steps < 0:
        parser.error("Invalid benchmark steps")

    if args.resume and args.benchmark_steps:
        parser.error(
            "Resume and benchmark are incompatible"
        )

    torch.manual_seed(args.seed)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    run_name = (
        args.run_name
        or f"memegpt_v3_sft_{args.init}"
    )

    if (
        Path(run_name).name != run_name
        or run_name in ("", ".", "..")
    ):
        parser.error("Invalid run name")

    output_dir = (
        ROOT / "checkpoints/v3" / run_name
    )

    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    history_path = output_dir / "history.json"

    if not args.benchmark_steps:

        if args.resume:

            if not last_path.exists():
                raise FileNotFoundError(last_path)

        elif best_path.exists() or last_path.exists():

            raise FileExistsError(
                "Run already exists. "
                "Use --resume or --run-name."
            )

    print("=" * 60)
    print("MEMEGPT V3 SUPERVISED FINE-TUNING")
    print("=" * 60)

    print("Device:", device)
    print("Initialization:", args.init)
    print("Run name:", run_name)

    # ======================================
    # Base checkpoint
    # ======================================

    base = torch.load(
        BASE_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = GPTConfig(**base["config"])

    tokenizer_proto = TOKENIZER_PATH.read_bytes()

    if tokenizer_proto != base["tokenizer_proto"]:

        raise ValueError(
            "Tokenizer mismatch with base model"
        )

    tokenizer = BPETokenizer(
        model_path=str(TOKENIZER_PATH)
    )

    assert (
        tokenizer.vocab_size
        == config.vocab_size
    )

    fingerprint = {
        "train": sha256_file(
            DATA_DIR / "train.jsonl"
        ),
        "val": sha256_file(
            DATA_DIR / "val.jsonl"
        ),
        "tokenizer": hashlib.sha256(
            tokenizer_proto
        ).hexdigest(),

        "base_checkpoint": sha256_file(
            BASE_CHECKPOINT
        )
    }

    # ======================================
    # Dataset
    # ======================================

    train_dataset = InstructionDataset(
        file_path=DATA_DIR / "train.jsonl",
        tokenizer=tokenizer,
        block_size=config.block_size
    )

    val_dataset = InstructionDataset(
        file_path=DATA_DIR / "val.jsonl",
        tokenizer=tokenizer,
        block_size=config.block_size
    )

    val_loader = create_loader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    print("\nTRAIN DATASET")
    print(json.dumps(
        train_dataset.summary(),
        indent=2
    ))

    print("\nVALIDATION DATASET")
    print(json.dumps(
        val_dataset.summary(),
        indent=2
    ))

    # ======================================
    # Model initialization
    # ======================================

    model = GPT(config).to(device)

    if args.init == "pretrained":

        model.load_state_dict(
            base["model_state_dict"]
        )

        print(
            "\nPretrained weights loaded:",
            base["epoch"]
        )

    else:

        print(
            "\nRandom initialization selected"
        )

    base_epoch = (
        base["epoch"]
        if args.init == "pretrained"
        else None
    )

    del base

    assert (
        model.token_embedding.weight
        is model.lm_head.weight
    )

    optimizer = create_optimizer(
        model,
        args.lr
    )

    steps_per_epoch = math.ceil(
        len(train_dataset) / args.batch_size
    )

    total_steps = (
        steps_per_epoch * args.epochs
    )

    warmup_steps = max(
        1,
        int(total_steps * 0.05)
    )

    training_config = {
        "init": args.init,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_lr": args.lr,
        "min_lr": args.lr * 0.1,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "patience": args.patience,
        "min_delta": 0.001,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
        "seed": args.seed,
        "device": device
    }

    print(
        "Parameters:",
        f"{model.count_parameters():,}"
    )

    print("Steps per epoch:", steps_per_epoch)
    print("Maximum steps:", total_steps)
    print("Warmup steps:", warmup_steps)

    # ======================================
    # Training state
    # ======================================

    start_epoch = 1
    global_step = 0

    best_epoch = 0
    best_val_loss = float("inf")

    early_stop_reference = float("inf")
    no_improvement = 0

    history = []

    processed_supervised = 0
    processed_input = 0
    processed_padding = 0

    previous_seconds = 0.0

    initial_validation = None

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

        if (
            checkpoint["training_config"]
            != training_config
        ):
            raise ValueError(
                "Training configuration mismatch"
            )

        if (
            checkpoint["dataset_fingerprint"]
            != fingerprint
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

        best_epoch = checkpoint["best_epoch"]

        best_val_loss = (
            checkpoint["best_val_loss"]
        )

        early_stop_reference = (
            checkpoint["early_stop_reference"]
        )

        no_improvement = (
            checkpoint["no_improvement"]
        )

        history = checkpoint["history"]

        initial_validation = (
            checkpoint["initial_validation"]
        )

        processed_supervised = (
            checkpoint["processed_supervised"]
        )

        processed_input = (
            checkpoint["processed_input"]
        )

        processed_padding = (
            checkpoint["processed_padding"]
        )

        previous_seconds = (
            checkpoint["training_seconds"]
        )

        restore_rng_state(
            checkpoint["rng_state"],
            device
        )

        del checkpoint

        if (
            start_epoch > args.epochs
            or no_improvement >= args.patience
        ):

            print("Training already completed.")
            return

        print(
            "\nResuming from epoch:",
            start_epoch
        )

    elif not args.benchmark_steps:

        initial_validation = evaluate(
            model,
            val_loader,
            device
        )

        print("\nINITIAL VALIDATION")

        print(json.dumps(
            initial_validation,
            indent=2
        ))

    # ======================================
    # Training
    # ======================================

    synchronize(device)

    start_time = time.perf_counter()

    session_supervised = 0
    session_input = 0

    model.train()

    print("\nTraining started...")

    for epoch in range(
        start_epoch,
        args.epochs + 1
    ):

        epoch_start = time.perf_counter()

        train_loader = create_loader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            seed=args.seed + epoch
        )

        loss_sum = 0.0
        epoch_supervised = 0

        epoch_input = 0
        epoch_padding = 0

        gradient_norm_sum = 0.0
        clipped_steps = 0
        epoch_steps = 0

        for x, y in train_loader:

            supervised = (
                y != IGNORE_INDEX
            ).sum().item()

            padding = (
                x == train_dataset.pad_id
            ).sum().item()

            real_input = x.numel() - padding

            if supervised == 0:
                raise RuntimeError(
                    "Empty supervised batch"
                )

            x = x.to(device)
            y = y.to(device)

            lr = get_lr(
                global_step,
                total_steps,
                warmup_steps,
                args.lr,
                args.lr * 0.1
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(
                set_to_none=True
            )

            _, loss = model(x, y)

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss"
                )

            loss.backward()

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True
                )
            )

            optimizer.step()

            global_step += 1
            epoch_steps += 1

            loss_value = loss.item()
            norm_value = grad_norm.item()

            gradient_norm_sum += norm_value

            if norm_value > 1.0:
                clipped_steps += 1

            loss_sum += (
                loss_value * supervised
            )

            epoch_supervised += supervised
            epoch_input += real_input
            epoch_padding += padding

            processed_supervised += supervised
            processed_input += real_input
            processed_padding += padding

            session_supervised += supervised
            session_input += real_input

            if global_step % 50 == 0:

                synchronize(device)

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                print(
                    f"Epoch {epoch:02d} | "
                    f"Step {global_step:05d} | "
                    f"Loss {loss_value:.4f} | "
                    f"LR {lr:.7f} | "
                    f"Grad {norm_value:.3f} | "
                    f"Speed "
                    f"{session_supervised / elapsed:,.0f} "
                    f"supervised tok/s"
                )

            # ==============================
            # Benchmark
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

                speed = (
                    session_supervised / elapsed
                )

                print("\n" + "=" * 60)
                print("SFT BENCHMARK COMPLETED")
                print("=" * 60)

                print("Initialization:", args.init)
                print("Steps:", global_step)

                print(
                    "Supervised tokens:",
                    session_supervised
                )

                print(
                    "Real input tokens:",
                    session_input
                )

                print(
                    "Elapsed:",
                    f"{elapsed:.2f}s"
                )

                print(
                    "Supervised tok/s:",
                    f"{speed:,.0f}"
                )

                print(
                    "Input tok/s:",
                    f"{session_input / elapsed:,.0f}"
                )

                print(
                    "Estimated epoch seconds:",
                    f"{train_dataset.completion_tokens / speed:.2f}"
                )

                print(
                    "Estimated training minutes:",
                    f"{train_dataset.completion_tokens * args.epochs / speed / 60:.2f}"
                )

                if device == "mps":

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

        assert (
            epoch_supervised
            == train_dataset.completion_tokens
        )

        train_loss = (
            loss_sum / epoch_supervised
        )

        validation = evaluate(
            model,
            val_loader,
            device
        )

        val_loss = validation["loss"]

        synchronize(device)

        epoch_seconds = (
            time.perf_counter()
            - epoch_start
        )

        is_best = val_loss < best_val_loss

        if is_best:

            best_val_loss = val_loss
            best_epoch = epoch

        if val_loss < (
            early_stop_reference - 0.001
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

            "val_perplexity":
                validation["perplexity"],

            "val_top1_accuracy_percent":
                validation["top1_accuracy_percent"],

            "val_top5_accuracy_percent":
                validation["top5_accuracy_percent"],

            "mean_gradient_norm":
                gradient_norm_sum / epoch_steps,

            "clipped_steps_percent":
                clipped_steps / epoch_steps * 100,

            "learning_rate": lr,

            "supervised_tokens":
                epoch_supervised,

            "input_tokens":
                epoch_input,

            "padding_tokens":
                epoch_padding,

            "epoch_seconds": epoch_seconds
        }

        history.append(metrics)

        print("\n" + "-" * 60)

        print(
            f"Epoch {epoch:02d} | "
            f"Train {train_loss:.4f} | "
            f"Val {val_loss:.4f} | "
            f"PPL {validation['perplexity']:.2f} | "
            f"Acc {validation['top1_accuracy_percent']:.2f}% | "
            f"Time {epoch_seconds:.2f}s"
        )

        print(
            "Mean gradient norm:",
            round(
                metrics["mean_gradient_norm"],
                4
            )
        )

        print(
            "Clipped steps:",
            f"{metrics['clipped_steps_percent']:.2f}%"
        )

        # ==================================
        # Checkpoint
        # ==================================

        checkpoint = {
            "model_version": "memegpt_v3_sft",

            "initialization": args.init,
            "base_epoch": base_epoch,

            "config": asdict(config),

            "training_config": training_config,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "tokenizer_proto":
                tokenizer_proto,

            "tokenizer_type":
                "sentencepiece_bpe",

            "pad_id":
                tokenizer.sp.pad_id(),

            "eos_id":
                tokenizer.sp.piece_to_id("<EOS>"),

            "dataset_fingerprint":
                fingerprint,

            "initial_validation":
                initial_validation,

            "epoch": epoch,
            "global_step": global_step,
            "val_loss": val_loss,

            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,

            "early_stop_reference":
                early_stop_reference,

            "no_improvement":
                no_improvement,

            "history": history,

            "rng_state":
                get_rng_state(device),

            "processed_supervised":
                processed_supervised,

            "processed_input":
                processed_input,

            "processed_padding":
                processed_padding,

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
            f"{no_improvement}/{args.patience}"
        )

        print("-" * 60)

        if no_improvement >= args.patience:

            print("Early stopping triggered")

            break

    synchronize(device)

    elapsed = (
        time.perf_counter() - start_time
    )

    if args.benchmark_steps:

        print("Benchmark ended.")
        print("Checkpoint saved: No")
        return

    # ======================================
    # Final report
    # ======================================

    best_metrics = next(
        item
        for item in history
        if item["epoch"] == best_epoch
    )

    report = {
        "model_version": "memegpt_v3_sft",

        "initialization": args.init,

        "parameters":
            model.count_parameters(),

        "initial_validation":
            initial_validation,

        "final_epoch": epoch,

        "best_epoch": best_epoch,

        "best_metrics": best_metrics,

        "global_step": global_step,

        "processed_supervised":
            processed_supervised,

        "processed_input":
            processed_input,

        "processed_padding":
            processed_padding,

        "training_minutes":
            (previous_seconds + elapsed) / 60,

        "best_checkpoint": str(best_path),

        "last_checkpoint": str(last_path)
    }

    atomic_json(
        report,
        output_dir / "report.json"
    )

    print("\n" + "=" * 60)
    print("SFT TRAINING COMPLETED")
    print("=" * 60)

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ))


if __name__ == "__main__":
    main()

