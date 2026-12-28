
import json
from pathlib import Path

import torch

from tokenizer import Tokenizer
from model import BigramLanguageModel


# Configuration
torch.manual_seed(42)

batch_size = 16
block_size = 32
max_iters = 3000
learning_rate = 0.01

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Device:", device)


# Load dataset
with open(
    "data/raw/memes.json",
    encoding="utf-8"
) as f:
    memes = json.load(f)

text = "\n".join(
    f"Topic: {m['topic']}\n"
    f"Setup: {m['setup']}\n"
    f"Punchline: {m['punchline']}\n"
    for m in memes
)


# Tokenizer
tokenizer = Tokenizer(text)

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

print("Vocabulary:", tokenizer.vocab_size)
print("Total tokens:", len(data))


# Training batch
def get_batch():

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


# Initialize model
model = BigramLanguageModel(
    tokenizer.vocab_size
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)


# Training
for step in range(max_iters):

    x, y = get_batch()

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if step % 300 == 0:
        print(
            f"Step {step}: "
            f"Loss {loss.item():.4f}"
        )


# Save model
Path("checkpoints").mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "chars": tokenizer.chars
    },
    "checkpoints/bigram.pt"
)

print("Model saved!")


# Generate text
model.eval()

context = torch.tensor(
    [tokenizer.encode("Topic: ")],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=300
)

print("\n--- Generated text ---\n")

print(
    tokenizer.decode(
        generated[0].tolist()
    )
)

