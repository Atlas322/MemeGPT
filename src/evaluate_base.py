
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from gpt_v3 import GPT, GPTConfig

from pretrain_dataset import (
    PretrainDataset,
    create_dataloader
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT
    / "checkpoints/v3/memegpt_v3_base_small/best.pt"
)


@torch.inference_mode()
def evaluate(model, loader, device):

    model.eval()

    loss_sum = 0.0
    total_tokens = 0

    correct_top1 = 0
    correct_top5 = 0

    if device == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        logits, loss = model(x, y)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss")

        count = y.numel()

        loss_sum += loss.item() * count
        total_tokens += count

        top1 = logits.argmax(dim=-1)

        correct_top1 += (
            top1 == y
        ).sum().item()

        top5 = logits.topk(
            5,
            dim=-1
        ).indices

        correct_top5 += (
            top5 == y.unsqueeze(-1)
        ).any(dim=-1).sum().item()

    if device == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    average_loss = loss_sum / total_tokens

    return {
        "tokens": total_tokens,
        "loss": average_loss,
        "perplexity": math.exp(average_loss),

        "top1_accuracy_percent":
            correct_top1 / total_tokens * 100,

        "top5_accuracy_percent":
            correct_top5 / total_tokens * 100,

        "seconds": round(elapsed, 4),

        "tokens_per_second": round(
            total_tokens / elapsed, 2
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT)
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    config = GPTConfig(
        **checkpoint["config"]
    )

    dataset = PretrainDataset(
        split=args.split,
        block_size=config.block_size
    )

    assert dataset.vocab_size == config.vocab_size

    tokenizer_hash = hashlib.sha256(
        checkpoint["tokenizer_proto"]
    ).hexdigest()

    assert tokenizer_hash == (
        dataset.metadata["tokenizer_sha256"]
    )

    if args.split == "val":

        assert (
            dataset.split_metadata["binary_sha256"]
            == checkpoint["dataset_fingerprint"]["val"]
        )

    loader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    print("Device:", device)
    print("Split:", args.split)

    # Random initialization baseline.

    torch.manual_seed(42)

    random_model = GPT(config).to(device)

    print("\nEvaluating random model...")

    random_result = evaluate(
        random_model,
        loader,
        device
    )

    del random_model

    if device == "mps":
        torch.mps.empty_cache()

    # Pretrained model.

    model = GPT(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Evaluating pretrained model...")

    trained_result = evaluate(
        model,
        loader,
        device
    )

    report = {
        "checkpoint": args.checkpoint,
        "device": device,
        "split": args.split,
        "epoch": checkpoint["epoch"],

        "parameters": model.count_parameters(),

        "dataset": dataset.summary(),

        "uniform_reference_loss":
            math.log(config.vocab_size),

        "random_model": random_result,

        "pretrained_model": trained_result,

        "loss_reduction_percent": (
            1 - trained_result["loss"]
            / random_result["loss"]
        ) * 100
    }

    print("\n" + "=" * 60)
    print("BASE MODEL EVALUATION")
    print("=" * 60)

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ))

    output_dir = ROOT / "outputs/v3"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        f"base_{args.split}_"
        f"{time.time_ns()}_evaluation.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("\nReport:", output_path)


if __name__ == "__main__":
    main()

