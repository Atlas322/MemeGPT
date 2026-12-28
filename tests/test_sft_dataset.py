
import sys
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from gpt_v3 import GPT, GPTConfig

from bpe_tokenizer import BPETokenizer

from instruction_dataset import (
    InstructionDataset,
    InstructionCollator,
    IGNORE_INDEX
)


CHECKPOINT = (
    ROOT
    / "checkpoints/v3/memegpt_v3_base_small/best.pt"
)

TOKENIZER = (
    ROOT
    / "tokenizers/v3/memegpt_v3_8192.model"
)


def main():

    torch.manual_seed(42)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("MEMEGPT V3 SFT INTEGRATION TEST")
    print("=" * 60)

    print("Device:", device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = GPTConfig(
        **checkpoint["config"]
    )

    tokenizer = BPETokenizer(
        model_path=str(TOKENIZER)
    )

    # Verify exact tokenizer compatibility.

    tokenizer_hash = hashlib.sha256(
        TOKENIZER.read_bytes()
    ).hexdigest()

    checkpoint_hash = hashlib.sha256(
        checkpoint["tokenizer_proto"]
    ).hexdigest()

    assert tokenizer_hash == checkpoint_hash

    assert (
        tokenizer.vocab_size
        == config.vocab_size
    )

    print("Tokenizer compatibility: PASS")

    # Load training and validation datasets.

    datasets = {}

    for split in ["train", "val"]:

        dataset = InstructionDataset(
            file_path=(
                ROOT
                / f"data/processed/{split}.jsonl"
            ),
            tokenizer=tokenizer,
            block_size=config.block_size
        )

        datasets[split] = dataset

        print(f"\n{split.upper()}")

        print(json.dumps(
            dataset.summary(),
            indent=2
        ))

        # Validate every encoded example.

        for example in dataset:

            x = example["input_ids"]
            y = example["target_ids"]

            prompt_length = example[
                "prompt_length"
            ]

            mask_length = prompt_length - 1

            assert x.shape == y.shape

            assert len(x) <= config.block_size

            assert (
                y[:mask_length] == IGNORE_INDEX
            ).all().item()

            assert (
                y[mask_length:] != IGNORE_INDEX
            ).all().item()

            assert torch.equal(
                x[prompt_length:],
                y[mask_length:-1]
            )

            assert (
                x != tokenizer.sp.unk_id()
            ).all().item()

            assert (
                x != tokenizer.sp.pad_id()
            ).all().item()

            valid = y[y != IGNORE_INDEX]

            assert (
                valid != tokenizer.sp.unk_id()
            ).all().item()

            assert (
                valid != tokenizer.sp.pad_id()
            ).all().item()

        print("All examples validated: PASS")

    train = datasets["train"]

    collator = InstructionCollator(
        pad_id=train.pad_id
    )

    loader = DataLoader(
        train,
        batch_size=8,
        shuffle=False,
        collate_fn=collator,
        num_workers=0
    )

    x, y = next(iter(loader))

    supervised_tokens = (
        y != IGNORE_INDEX
    ).sum().item()

    padding_tokens = (
        x == train.pad_id
    ).sum().item()

    ignored_tokens = (
        y == IGNORE_INDEX
    ).sum().item()

    assert (
        y[x == train.pad_id] == IGNORE_INDEX
    ).all().item()

    print("\nBATCH TEST")

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    print("Supervised tokens:", supervised_tokens)
    print("Ignored targets:", ignored_tokens)
    print("Padding tokens:", padding_tokens)

    print("Padding mask: PASS")

    # Load pretrained model.

    model = GPT(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    assert (
        model.token_embedding.weight
        is model.lm_head.weight
    )

    print("\nPretrained weights loaded: PASS")
    print("Base epoch:", checkpoint["epoch"])
    print("Parameters:", model.count_parameters())

    x = x.to(device)
    y = y.to(device)

    # Verify masked cross entropy.

    model.eval()

    with torch.no_grad():

        logits, loss = model(x, y)

        valid = y != IGNORE_INDEX

        manual_loss = F.cross_entropy(
            logits[valid],
            y[valid]
        )

    assert torch.allclose(
        loss,
        manual_loss,
        atol=1e-5,
        rtol=1e-5
    )

    print("\nLOSS TEST")

    print("Logits shape:", logits.shape)
    print("Initial SFT batch loss:", loss.item())
    print("Manual masked loss:", manual_loss.item())
    print("Masked cross entropy: PASS")

    # Compare against randomly initialized model.

    torch.manual_seed(42)

    random_model = GPT(config).to(device)

    random_model.eval()

    with torch.no_grad():

        _, random_loss = random_model(x, y)

    print(
        "Random model batch loss:",
        random_loss.item()
    )

    del random_model

    # Verify one SFT optimizer update.

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    before = (
        model.token_embedding.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad(set_to_none=True)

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

    weight_change = (
        model.token_embedding.weight.detach()
        - before
    ).abs().mean().item()

    assert weight_change > 0

    print("\nOPTIMIZER TEST")

    print("Gradient norm:", grad_norm.item())
    print("Mean weight change:", weight_change)

    print("Backpropagation: PASS")
    print("Optimizer update: PASS")

    # Inspect one real training example.

    example = train[0]

    targets = example["target_ids"]

    valid_targets = targets[
        targets != IGNORE_INDEX
    ]

    print("\nFIRST TRAINING EXAMPLE")

    print("ID:", example["id"])

    print("\nPrompt:")

    print(tokenizer.decode(
        example["input_ids"][
            :example["prompt_length"]
        ].tolist()
    ))

    print("\nSupervised completion:")

    print(tokenizer.decode(
        valid_targets.tolist()
    ))

    print("\nCheckpoint saved: No")

    print("\n" + "=" * 60)
    print("ALL SFT INTEGRATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

