
import sys
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# Allow imports from src/.

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from gpt import MemeGPT
from bpe_tokenizer import BPETokenizer

from instruction_dataset import (
    InstructionDataset,
    InstructionCollator,
    IGNORE_INDEX
)


# ==========================================
# Configuration
# ==========================================

torch.manual_seed(42)

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

block_size = 192
batch_size = 4
learning_rate = 3e-4

print("=" * 60)
print("MEMEGPT V2 MODEL INTEGRATION TEST")
print("=" * 60)

print("Device:", device)


# ==========================================
# Tokenizer
# ==========================================

tokenizer = BPETokenizer(
    model_path=str(
        ROOT / "tokenizers/memegpt_mn_bpe.model"
    )
)

print("Vocabulary:", tokenizer.vocab_size)


# ==========================================
# Dataset
# ==========================================

dataset = InstructionDataset(
    file_path=ROOT / "data/processed/train.jsonl",
    tokenizer=tokenizer,
    block_size=block_size
)

collator = InstructionCollator(
    pad_id=dataset.pad_id
)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=False,
    collate_fn=collator,
    num_workers=0
)

x, y = next(iter(loader))

x = x.to(device)
y = y.to(device)

print("\nInput shape:", x.shape)
print("Target shape:", y.shape)


# ==========================================
# Model initialization
# ==========================================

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

print("\nModel parameters:", f"{total_parameters:,}")

print(
    "FP32 weights:",
    round(total_parameters * 4 / 1024**2, 2),
    "MiB"
)


# ==========================================
# Forward pass
# ==========================================

model.eval()

with torch.no_grad():

    logits, loss = model(x, y)

assert logits.shape == (
    x.shape[0],
    x.shape[1],
    tokenizer.vocab_size
)

assert torch.isfinite(loss).item()

print("\nFORWARD PASS")

print("Logits shape:", logits.shape)
print("Initial loss:", loss.item())

print(
    "Uniform prediction reference:",
    math.log(tokenizer.vocab_size)
)

print("Forward pass: PASS")


# ==========================================
# Masked loss verification
# ==========================================

valid_mask = y != IGNORE_INDEX

valid_logits = logits[valid_mask]
valid_targets = y[valid_mask]

manual_loss = F.cross_entropy(
    valid_logits,
    valid_targets
)

difference = abs(
    loss.item() - manual_loss.item()
)

print("\nMASKED LOSS TEST")

print(
    "Supervised positions:",
    valid_mask.sum().item()
)

print(
    "Ignored positions:",
    (~valid_mask).sum().item()
)

print(
    "Valid logits shape:",
    valid_logits.shape
)

print("Model loss:", loss.item())
print("Manual loss:", manual_loss.item())
print("Difference:", difference)

assert torch.allclose(
    loss,
    manual_loss,
    atol=1e-5,
    rtol=1e-5
)

print("Masked loss: PASS")


# ==========================================
# Right padding invariance
# ==========================================

example = dataset[0]

length = len(example["input_ids"])

single_x = example["input_ids"].unsqueeze(0)
single_x = single_x.to(device)

with torch.no_grad():

    single_logits, _ = model(single_x)

    batch_logits = logits[0:1, :length, :]

padding_difference = (
    single_logits - batch_logits
).abs().max().item()

print("\nPADDING TEST")

print("Original sequence length:", length)
print("Padded sequence length:", x.shape[1])
print("Maximum logits difference:", padding_difference)

assert torch.allclose(
    single_logits,
    batch_logits,
    atol=1e-4,
    rtol=1e-4
)

print("Right padding invariance: PASS")


# ==========================================
# Optimizer
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.01
)


# ==========================================
# Save initial weights for comparison
# ==========================================

before = (
    model.lm_head.weight
    .detach()
    .clone()
)


# ==========================================
# Backpropagation
# ==========================================

model.train()

optimizer.zero_grad(
    set_to_none=True
)

_, train_loss = model(x, y)

assert torch.isfinite(train_loss).item()

train_loss.backward()

gradient_count = 0

for name, parameter in model.named_parameters():

    if parameter.grad is not None:

        gradient_count += 1

        assert torch.isfinite(
            parameter.grad
        ).all().item(), (
            f"Invalid gradient: {name}"
        )

assert gradient_count > 0

print("\nBACKPROPAGATION TEST")

print("Training loss:", train_loss.item())

print(
    "Parameter tensors with gradients:",
    gradient_count
)

print("Backpropagation: PASS")


# ==========================================
# Gradient clipping
# ==========================================

gradient_norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)

assert torch.isfinite(
    gradient_norm
).item()

print(
    "Gradient norm before clipping:",
    gradient_norm.item()
)


# ==========================================
# Optimizer update
# ==========================================

optimizer.step()

after = model.lm_head.weight.detach()

weight_change = (
    after - before
).abs().mean().item()

assert weight_change > 0

print("\nOPTIMIZER TEST")

print(
    "Mean weight change:",
    weight_change
)

print("Optimizer update: PASS")


# ==========================================
# Loss after one update
# ==========================================

model.eval()

with torch.no_grad():

    _, updated_loss = model(x, y)

assert torch.isfinite(updated_loss).item()

print("\nLOSS COMPARISON")

print("Before update:", loss.item())
print("After update:", updated_loss.item())

print(
    "Loss difference:",
    loss.item() - updated_loss.item()
)

if device == "mps":
    torch.mps.synchronize()

print("\n" + "=" * 60)
print("ALL MODEL INTEGRATION TESTS PASSED")
print("=" * 60)

