
import time
from pathlib import Path

import torch

from bpe_tokenizer import BPETokenizer
from gpt import MemeGPT


# ==========================================
# Configuration
# ==========================================

torch.manual_seed(42)

batch_size = 32
block_size = 128
max_iters = 5000
eval_interval = 250
eval_iters = 50
learning_rate = 3e-4

patience = 4
min_delta = 0.001

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Device:", device)


# ==========================================
# Load tokenizer
# ==========================================

tokenizer = BPETokenizer()


# ==========================================
# Load datasets
# ==========================================

train_text = Path("data/train.txt").read_text(
    encoding="utf-8"
)

val_text = Path("data/val.txt").read_text(
    encoding="utf-8"
)

train_data = torch.tensor(
    tokenizer.encode(train_text),
    dtype=torch.long
)

val_data = torch.tensor(
    tokenizer.encode(val_text),
    dtype=torch.long
)

print("Vocabulary:", tokenizer.vocab_size)
print("Training characters:", len(train_text))
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))

print(
    "Compression ratio:",
    round(len(train_text) / len(train_data), 2)
)

assert len(train_data) > block_size
assert len(val_data) > block_size


# ==========================================
# Batch sampling
# ==========================================

def get_batch(split, generator=None):

    data = (
        train_data
        if split == "train"
        else val_data
    )

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,),
        generator=generator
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


# ==========================================
# Model configuration
# ==========================================

config = {
    "vocab_size": tokenizer.vocab_size,
    "n_embd": 128,
    "num_heads": 4,
    "n_layer": 4,
    "block_size": block_size
}


# ==========================================
# Initialize model
# ==========================================

model = MemeGPT(**config).to(device)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("Parameters:", total_parameters)


# ==========================================
# Optimizer
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.01
)


# ==========================================
# Evaluation
# ==========================================

@torch.no_grad()
def estimate_loss():

    results = {}

    model.eval()

    for split in ["train", "val"]:

        # Use the same evaluation batches
        # every time for consistent comparison.
        generator = torch.Generator()
        generator.manual_seed(
            1234 if split == "train" else 5678
        )

        losses = []

        for _ in range(eval_iters):

            x, y = get_batch(
                split,
                generator=generator
            )

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train()

    return results


# ==========================================
# Checkpoint saving
# ==========================================

Path("checkpoints").mkdir(exist_ok=True)


def save_checkpoint(path, step, val_loss):

    torch.save(
        {
            "model_state_dict": model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "config": config,

            "tokenizer_type": "bpe",

            "tokenizer_proto":
                tokenizer.sp.serialized_model_proto(),

            "step": step,

            "val_loss": val_loss,

            "training_config": {
                "batch_size": batch_size,
                "block_size": block_size,
                "learning_rate": learning_rate,
                "patience": patience,
                "min_delta": min_delta
            }
        },
        path
    )


# ==========================================
# Training state
# ==========================================

start_time = time.perf_counter()

best_val_loss = float("inf")
best_step = 0

early_stop_reference = float("inf")
no_improvement = 0

processed_tokens = 0

model.train()

print("\nTraining started...")
print("Early stopping patience:", patience)
print("Minimum improvement:", min_delta)
print("-" * 65)


# ==========================================
# Training loop
# ==========================================

for step in range(max_iters + 1):

    # --------------------------------------
    # Evaluation
    # --------------------------------------

    if step % eval_interval == 0 or step == max_iters:

        losses = estimate_loss()

        if device == "mps":
            torch.mps.synchronize()

        elapsed = time.perf_counter() - start_time

        tokens_per_second = (
            processed_tokens / max(elapsed, 1e-8)
        )

        print(
            f"Step {step:5d} | "
            f"Train {losses['train']:.4f} | "
            f"Val {losses['val']:.4f} | "
            f"Time {elapsed:.1f}s | "
            f"Speed {tokens_per_second:,.0f} tok/s"
        )

        # ----------------------------------
        # Save absolute best checkpoint
        # ----------------------------------

        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]
            best_step = step

            save_checkpoint(
                "checkpoints/memegpt_bpe_best.pt",
                step,
                best_val_loss
            )

            print(
                f"  -> Best checkpoint saved "
                f"(val: {best_val_loss:.4f})"
            )

        # ----------------------------------
        # Early stopping
        # ----------------------------------

        if losses["val"] < (
            early_stop_reference - min_delta
        ):

            early_stop_reference = losses["val"]
            no_improvement = 0

        else:

            no_improvement += 1

            print(
                f"  -> No improvement: "
                f"{no_improvement}/{patience}"
            )

            if no_improvement >= patience:

                print("\nEarly stopping triggered!")
                print("Stopped at step:", step)

                break

    # Stop after final evaluation
    if step == max_iters:
        break

    # --------------------------------------
    # Get training batch
    # --------------------------------------

    x, y = get_batch("train")

    # --------------------------------------
    # Forward pass
    # --------------------------------------

    _, loss = model(x, y)

    # --------------------------------------
    # Clear previous gradients
    # --------------------------------------

    optimizer.zero_grad(
        set_to_none=True
    )

    # --------------------------------------
    # Backpropagation
    # --------------------------------------

    loss.backward()

    # --------------------------------------
    # Gradient clipping
    # --------------------------------------

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # --------------------------------------
    # Update weights
    # --------------------------------------

    optimizer.step()

    processed_tokens += (
        batch_size * block_size
    )


# ==========================================
# Save final checkpoint
# ==========================================

save_checkpoint(
    "checkpoints/memegpt_bpe.pt",
    step,
    losses["val"]
)


# ==========================================
# Training summary
# ==========================================

if device == "mps":
    torch.mps.synchronize()

total_time = time.perf_counter() - start_time

print("\n" + "=" * 50)
print("TRAINING COMPLETED")
print("=" * 50)

print("Parameters:", total_parameters)
print("Final step:", step)
print("Best step:", best_step)

print(
    "Best validation loss:",
    f"{best_val_loss:.6f}"
)

print(
    "Final training loss:",
    f"{losses['train']:.6f}"
)

print(
    "Final validation loss:",
    f"{losses['val']:.6f}"
)

print(
    "Processed tokens:",
    f"{processed_tokens:,}"
)

print(
    "Training time:",
    f"{total_time:.2f}s"
)

print(
    "Average speed:",
    f"{processed_tokens / max(total_time, 1e-8):,.0f} tokens/sec"
)


# ==========================================
# Load best checkpoint
# ==========================================

checkpoint = torch.load(
    "checkpoints/memegpt_bpe_best.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ==========================================
# Generate sample memes
# ==========================================

topics = [
    "programming",
    "relationship",
    "salary",
    "gaming",
    "student"
]

print("\n" + "=" * 50)
print("GENERATED MEMES")
print("=" * 50)

for topic in topics:

    prompt = (
        f"<BOS> Topic: {topic} Setup:"
    )

    context = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=60,
        temperature=0.7,
        top_k=10
    )

    result = tokenizer.decode(
        generated[0].tolist()
    )

    result = result.split("<EOS>")[0]

    result = result.replace("<BOS>", "")
    result = result.replace("Setup:", "\nSetup:")
    result = result.replace(
        "Punchline:",
        "\nPunchline:"
    )

    print("\n" + "-" * 40)
    print(result.strip())

print("\nDone!")

