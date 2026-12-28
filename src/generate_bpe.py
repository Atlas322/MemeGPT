
import sys

import torch
import sentencepiece as spm

from gpt import MemeGPT


sys.stdin.reconfigure(
    encoding="utf-8",
    errors="strict"
)

sys.stdout.reconfigure(
    encoding="utf-8",
    errors="replace"
)


# Device
device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# Load checkpoint
checkpoint = torch.load(
    "checkpoints/memegpt_bpe_best.pt",
    map_location="cpu",
    weights_only=True
)


# Restore tokenizer
tokenizer = spm.SentencePieceProcessor(
    model_proto=checkpoint["tokenizer_proto"]
)


# Restore model
model = MemeGPT(
    **checkpoint["config"]
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


TOPICS = {
    "программист": "programming",
    "код": "programming",
    "хайр": "relationship",
    "дурлал": "relationship",
    "цалин": "salary",
    "мөнгө": "salary",
    "оюутан": "student",
    "тоглоом": "gaming",
    "ажил": "workplace",
    "гэр бүл": "family",
    "монгол": "mongolian lifestyle",
    "сошиал": "social media"
}


def generate_meme(
    topic,
    temperature=0.5,
    top_k=5
):

    topic = topic.lower().strip()
    topic = TOPICS.get(topic, topic)

    prompt = (
        f"<BOS>\n"
        f"Topic: {topic}\n"
        f"Setup:"
    )

    ids = tokenizer.encode(
        prompt,
        out_type=int
    )

    if tokenizer.unk_id() in ids:
        return "Unknown token in topic."

    context = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=80,
        temperature=temperature,
        top_k=top_k
    )

    result = tokenizer.decode(
        generated[0].tolist()
    )

    result = result.split("<EOS>")[0]

    result = result.replace("<BOS>", "")

    # Restore readable formatting
    result = result.replace(
        "Setup:", "\nSetup:"
    )

    result = result.replace(
        "Punchline:", "\nPunchline:"
    )

    return result.strip()


print("=" * 40)
print("MemeGPT v0.4 — BPE")
print("=" * 40)

print("Device:", device)
print("Vocabulary:", tokenizer.get_piece_size())

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)

print("Best step:", checkpoint["step"])
print("Validation loss:", checkpoint["val_loss"])


while True:

    try:

        topic = input("\nTopic > ").strip()

        if topic.lower() in ["exit", "quit"]:
            break

        if not topic:
            continue

        print("\n--- MemeGPT ---\n")

        print(generate_meme(topic))

    except UnicodeDecodeError:

        print("Invalid UTF-8 input.")

    except (KeyboardInterrupt, EOFError):

        print("\nGoodbye!")
        break

