
import json
from pathlib import Path


class Tokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)

        self.stoi = {
            char: i for i, char in enumerate(self.chars)
        }

        self.itos = {
            i: char for i, char in enumerate(self.chars)
        }

    def encode(self, text):
        return [self.stoi[char] for char in text]

    def decode(self, tokens):
        return "".join(self.itos[token] for token in tokens)


if __name__ == "__main__":
    path = Path("data/raw/memes.json")

    with path.open(encoding="utf-8") as f:
        memes = json.load(f)

    text = "\n".join(
        f"Topic: {m['topic']}\n"
        f"Setup: {m['setup']}\n"
        f"Punchline: {m['punchline']}\n"
        for m in memes
    )

    tokenizer = Tokenizer(text)

    print("Dataset length:", len(text))
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Vocabulary:", tokenizer.chars)

    sample = "Цалин буусан өдөр"

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print("Original:", sample)
    print("Encoded:", encoded)
    print("Decoded:", decoded)

