
import sys
import unicodedata

import torch

from tokenizer import Tokenizer
from gpt import MemeGPT


# UTF-8 configuration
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
    "checkpoints/memegpt_best.pt",
    map_location="cpu",
    weights_only=True
)

config = checkpoint["config"]

tokenizer = Tokenizer(
    "".join(checkpoint["chars"])
)

model = MemeGPT(**config).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# Topic mapping
TOPICS = {
    "программист": "programming",
    "код": "programming",
    "программчлал": "programming",
    "хайр": "relationship",
    "дурлал": "relationship",
    "харилцаа": "relationship",
    "цалин": "salary",
    "мөнгө": "salary",
    "оюутан": "student",
    "сургууль": "student",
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

    topic = unicodedata.normalize(
        "NFC", topic
    ).lower().strip()

    topic = TOPICS.get(topic, topic)

    prompt = (
        f"<BOS>\n"
        f"Topic: {topic}\n"
        f"Setup: "
    )

    unknown = (
        set(prompt) - set(tokenizer.chars)
    )

    if unknown:
        return (
            f"Unknown characters: {unknown}"
        )

    context = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=150,
        temperature=temperature,
        top_k=top_k
    )

    result = tokenizer.decode(
        generated[0].tolist()
    )

    result = result.split("<EOS>")[0]

    result = result.replace("<BOS>", "")

    return result.strip()


print("=" * 40)
print("MemeGPT v0.3")
print("=" * 40)

print("Device:", device)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)

print("\nAvailable topics:")
print("programming, relationship, salary")
print("student, gaming, workplace, family")
print("mongolian lifestyle, social media")
print("\nType 'exit' to quit.")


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

        print(
            "Invalid UTF-8 input. "
            "Please check terminal encoding."
        )

    except (KeyboardInterrupt, EOFError):

        print("\nGoodbye!")
        break

