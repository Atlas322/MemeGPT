
import json
import time
import re
from pathlib import Path
from collections import Counter

import torch
import sentencepiece as spm

from gpt import MemeGPT


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

checkpoint = torch.load(
    "checkpoints/memegpt_bpe_best.pt",
    map_location="cpu",
    weights_only=True
)

tokenizer = spm.SentencePieceProcessor(
    model_proto=checkpoint["tokenizer_proto"]
)

model = MemeGPT(
    **checkpoint["config"]
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# Load original dataset
with open(
    "data/raw/memes.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)


def normalize(text):
    return " ".join(
        text.lower().strip().split()
    )


original_memes = {
    (
        normalize(m["setup"]),
        normalize(m["punchline"])
    )
    for m in dataset
}


topics = sorted({
    m["topic"] for m in dataset
})

samples_per_topic = 10

results = []

start_time = time.perf_counter()

total_tokens = 0


def generate_meme(topic):

    prompt = (
        f"<BOS> Topic: {topic} Setup:"
    )

    ids = tokenizer.encode(
        prompt,
        out_type=int
    )

    context = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=60,
        temperature=0.7,
        top_k=10
    )

    token_count = (
        generated.shape[1] - len(ids)
    )

    text = tokenizer.decode(
        generated[0].tolist()
    )

    text = text.split("<EOS>")[0]

    match = re.search(
        r"Setup:\s*(.*?)\s*Punchline:\s*(.+)",
        text,
        re.DOTALL
    )

    if match:

        setup = match.group(1).strip()
        punchline = match.group(2).strip()

    else:

        setup = ""
        punchline = ""

    valid = bool(setup and punchline)

    key = (
        normalize(setup),
        normalize(punchline)
    )

    copied = valid and key in original_memes

    return {
        "topic": topic,
        "text": text,
        "setup": setup,
        "punchline": punchline,
        "valid_format": valid,
        "copied": copied,
        "tokens": token_count
    }


for topic in topics:

    print("Evaluating:", topic)

    for _ in range(samples_per_topic):

        result = generate_meme(topic)

        results.append(result)

        total_tokens += result["tokens"]


if device == "mps":
    torch.mps.synchronize()

elapsed = time.perf_counter() - start_time


# Calculate metrics
total = len(results)

valid_results = [
    r for r in results
    if r["valid_format"]
]

valid = len(valid_results)

copied = sum(
    r["copied"] for r in valid_results
)

unique = len({
    (
        normalize(r["setup"]),
        normalize(r["punchline"])
    )
    for r in valid_results
})


print("\n" + "=" * 40)
print("MemeGPT Evaluation Report")
print("=" * 40)

print("Total samples:", total)

print(
    "Format accuracy:",
    f"{valid / max(total, 1):.2%}"
)

print(
    "Exact copy rate:",
    f"{copied / max(valid, 1):.2%}"
)

print(
    "Exact-match novelty:",
    f"{(valid - copied) / max(valid, 1):.2%}"
)

print(
    "Diversity:",
    f"{unique / max(valid, 1):.2%}"
)

print("Unique memes:", unique)

print(
    "Generation time:",
    f"{elapsed:.2f}s"
)

print(
    "Tokens per second:",
    f"{total_tokens / elapsed:.2f}"
)


Path("outputs").mkdir(exist_ok=True)

with open(
    "outputs/evaluation.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        ensure_ascii=False,
        indent=2
    )

print("\nSaved: outputs/evaluation.json")

