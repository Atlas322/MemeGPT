
import sys
import math
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from gpt_v3 import GPT, GPTConfig

from pretrain_dataset import (
    PretrainDataset,
    create_dataloader
)


def main():

    torch.manual_seed(42)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("MEMEGPT V3 ARCHITECTURE TEST")
    print("=" * 60)

    print("Device:", device)

    # ======================================
    # Parameter comparison
    # ======================================

    configs = {
        "small": GPTConfig(
            n_embd=128,
            n_head=4,
            n_layer=4
        ),

        "medium": GPTConfig(
            n_embd=192,
            n_head=6,
            n_layer=6
        ),

        "large": GPTConfig(
            n_embd=256,
            n_head=8,
            n_layer=6
        )
    }

    print("\nMODEL SIZES")

    for name, config in configs.items():

        candidate = GPT(config)

        params = (
            candidate.count_parameters()
        )

        print(
            f"{name}: "
            f"{params:,} parameters | "
            f"{params * 4 / 1024**2:.2f} MiB"
        )

        del candidate

    # ======================================
    # Initialize Small model
    # ======================================

    config = configs["small"]

    model = GPT(config).to(device)

    # ======================================
    # Weight tying test
    # ======================================

    assert (
        model.token_embedding.weight
        is model.lm_head.weight
    )

    print("\nWeight tying: PASS")

    # ======================================
    # Dataset
    # ======================================

    dataset = PretrainDataset(
        split="train",
        block_size=config.block_size
    )

    assert dataset.vocab_size == (
        config.vocab_size
    )

    loader = create_dataloader(
        dataset,
        batch_size=4,
        shuffle=True,
        seed=42
    )

    x, y = next(iter(loader))

    x = x.to(device)
    y = y.to(device)

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    # ======================================
    # Forward pass
    # ======================================

    model.eval()

    with torch.no_grad():

        logits, loss = model(x, y)

    assert logits.shape == (
        4,
        config.block_size,
        config.vocab_size
    )

    assert torch.isfinite(loss).item()

    print("\nFORWARD TEST")

    print("Logits shape:", logits.shape)
    print("Initial loss:", loss.item())

    print(
        "Uniform reference:",
        math.log(config.vocab_size)
    )

    print("Forward pass: PASS")

    # ======================================
    # Causal attention test
    # ======================================

    changed_x = x.clone()

    boundary = 128

    changed_x[:, boundary:] = torch.randint(
        0,
        config.vocab_size,
        changed_x[:, boundary:].shape,
        device=device
    )

    with torch.no_grad():

        changed_logits, _ = model(changed_x)

    original_prefix = logits[:, :boundary]

    changed_prefix = (
        changed_logits[:, :boundary]
    )

    difference = (
        original_prefix - changed_prefix
    ).abs().max().item()

    assert torch.allclose(
        original_prefix,
        changed_prefix,
        atol=1e-4,
        rtol=1e-4
    )

    print("\nCAUSAL ATTENTION TEST")

    print(
        "Future-token leakage difference:",
        difference
    )

    print("Causal attention: PASS")

    # ======================================
    # Masked loss compatibility
    # ======================================

    masked_y = y.clone()

    masked_y[:, :64] = -100

    with torch.no_grad():

        masked_logits, masked_loss = model(
            x, masked_y
        )

    valid = masked_y != -100

    manual_loss = F.cross_entropy(
        masked_logits[valid],
        masked_y[valid]
    )

    assert torch.allclose(
        masked_loss,
        manual_loss,
        atol=1e-5,
        rtol=1e-5
    )

    print("Masked loss compatibility: PASS")

    # ======================================
    # Backpropagation
    # ======================================

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4
    )

    before = (
        model.token_embedding.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    _, train_loss = model(x, y)

    train_loss.backward()

    for name, parameter in (
        model.named_parameters()
    ):

        assert parameter.grad is not None, name

        assert torch.isfinite(
            parameter.grad
        ).all().item(), name

    grad_norm = (
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )
    )

    optimizer.step()

    change = (
        model.token_embedding.weight
        .detach() - before
    ).abs().mean().item()

    assert change > 0

    print("\nOPTIMIZER TEST")

    print("Training loss:", train_loss.item())

    print(
        "Gradient norm:",
        grad_norm.item()
    )

    print("Mean weight change:", change)

    print("Backpropagation: PASS")
    print("Optimizer update: PASS")

    # ======================================
    # Generation
    # ======================================

    model.eval()

    generated = model.generate(
        x[:1, :16],
        max_new_tokens=10,
        temperature=0.8,
        top_k=20
    )

    assert generated.shape == (1, 26)

    print("\nGeneration shape:", generated.shape)

    print("Generation: PASS")

    if device == "mps":

        torch.mps.synchronize()

    print("\n" + "=" * 60)
    print("ALL GPT V3 TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

