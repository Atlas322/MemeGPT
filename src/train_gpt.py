
import time
from pathlib import Path

import torch

from tokenizer import Tokenizer
from gpt import MemeGPT


# Configuration
torch.manual_seed(42)

batch_size = 32
block_size = 128
max_iters = 10000
eval_interval = 500
eval_iters = 50
learning_rate = 3e-4

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Device:", device)


# Load datasets
train_text = Path("data/train.txt").read_text(
    encoding="utf-8"
)

val_text = Path("data/val.txt").read_text(
    encoding="utf-8"
)


# Tokenizer
tokenizer = Tokenizer(train_text + val_text)

train_data = torch.tensor(
    tokenizer.encode(train_text),
    dtype=torch.long
)

val_data = torch.tensor(
    tokenizer.encode(val_text),
    dtype=torch.long
)

print("Vocabulary:", tokenizer.vocab_size)
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# Batch sampling
def get_batch(split):

    data = (
        train_data
        if split == "train"
        else val_data
    )

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# Model configuration
config = {
    "vocab_size": tokenizer.vocab_size,
    "n_embd": 128,
    "num_heads": 4,
    "n_layer": 4,
    "block_size": 128
}


# Initialize model
model = MemeGPT(**config).to(device)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)


# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# Evaluation
@torch.no_grad()
def estimate_loss():

    results = {}

    model.eval()

    for split in ["train", "val"]:

        losses = []

        for _ in range(eval_iters):

            x, y = get_batch(split)

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train()

    return results


# Training
start_time = time.time()
best_val_loss = float("inf")

Path("checkpoints").mkdir(exist_ok=True)

for step in range(max_iters + 1):

    if step % eval_interval == 0:

        losses = estimate_loss()

        elapsed = time.time() - start_time

        print(
            f"Step {step:4d} | "
            f"Train {losses['train']:.4f} | "
            f"Val {losses['val']:.4f} | "
            f"Time {elapsed:.1f}s"
        )

        # Save best checkpoint
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "chars": tokenizer.chars,
                    "step": step,
                    "val_loss": best_val_loss
                },
                "checkpoints/memegpt_best.pt"
            )

    if step == max_iters:
        break

    x, y = get_batch("train")

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()


# Save final model
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": config,
        "chars": tokenizer.chars
    },
    "checkpoints/memegpt.pt"
)

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)


# Generate sample
model.eval()

prompt = "<BOS>\nTopic: programming\n"

context = torch.tensor(
    [tokenizer.encode(prompt)],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=150,
    temperature=0.8
)

print("\n--- Generated Meme ---\n")

print(
    tokenizer.decode(
        generated[0].tolist()
    )
)

