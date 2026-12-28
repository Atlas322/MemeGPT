
import json
import random
import unicodedata
from pathlib import Path


random.seed(42)

RAW_PATH = Path("data/raw/memes.json")
TRAIN_PATH = Path("data/train.txt")
VAL_PATH = Path("data/val.txt")


def clean_text(text):

    text = unicodedata.normalize("NFC", text)

    return " ".join(text.strip().split())


def format_meme(meme):

    return (
        "<BOS>\n"
        f"Topic: {meme['topic']}\n"
        f"Setup: {meme['setup']}\n"
        f"Punchline: {meme['punchline']}\n"
        "<EOS>\n"
    )


with RAW_PATH.open(encoding="utf-8") as f:
    raw_memes = json.load(f)


memes = []
seen = set()

for item in raw_memes:

    meme = {
        "topic": clean_text(item["topic"]),
        "setup": clean_text(item["setup"]),
        "punchline": clean_text(item["punchline"])
    }

    if not all(meme.values()):
        continue

    key = (
        meme["setup"].casefold(),
        meme["punchline"].casefold()
    )

    if key in seen:
        continue

    seen.add(key)

    memes.append(meme)


if len(memes) < 2:
    raise ValueError("Not enough unique memes")


random.shuffle(memes)

split = int(len(memes) * 0.9)

train_memes = memes[:split]
val_memes = memes[split:]


train_text = "\n".join(
    format_meme(m) for m in train_memes
)

val_text = "\n".join(
    format_meme(m) for m in val_memes
)


TRAIN_PATH.write_text(
    train_text,
    encoding="utf-8"
)

VAL_PATH.write_text(
    val_text,
    encoding="utf-8"
)


print("Raw memes:", len(raw_memes))
print("Clean memes:", len(memes))
print("Removed:", len(raw_memes) - len(memes))

print("Training memes:", len(train_memes))
print("Validation memes:", len(val_memes))

print("Training characters:", len(train_text))
print("Validation characters:", len(val_text))

print("Dataset prepared successfully!")

