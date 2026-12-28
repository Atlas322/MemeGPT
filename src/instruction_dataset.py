
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from bpe_tokenizer import BPETokenizer


IGNORE_INDEX = -100


class InstructionDataset(Dataset):

    def __init__(
        self,
        file_path,
        tokenizer,
        block_size=192
    ):

        self.file_path = Path(file_path)
        self.tokenizer = tokenizer
        self.block_size = block_size

        self.pad_id = tokenizer.sp.pad_id()
        self.eos_id = tokenizer.sp.piece_to_id("<EOS>")

        self.examples = []

        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.max_length = 0

        if self.pad_id < 0:
            raise ValueError("Tokenizer has no PAD token")

        self._load_dataset()

    def _load_dataset(self):

        with self.file_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                item = json.loads(line)

                example = self._encode_example(
                    item,
                    line_number
                )

                self.examples.append(example)

        if not self.examples:
            raise ValueError("Dataset is empty")

    def _encode_example(self, item, line_number):

        record_id = item["id"]

        prompt = item["prompt"]
        completion = item["completion"]
        text = item["text"]

        if text != prompt + completion:

            raise ValueError(
                f"{record_id}: Text mismatch"
            )

        # Encode prompt separately to identify
        # the completion boundary.

        prompt_ids = self.tokenizer.encode(prompt)

        # Encode the complete sequence only once.

        full_ids = self.tokenizer.encode(text)

        prompt_length = len(prompt_ids)

        # Verify tokenizer boundary.

        if full_ids[:prompt_length] != prompt_ids:

            raise ValueError(
                f"{record_id}: Token boundary mismatch"
            )

        if self.tokenizer.decode(full_ids) != text:

            raise ValueError(
                f"{record_id}: Round-trip mismatch"
            )

        # Verify EOS marker.

        if self.eos_id not in full_ids[prompt_length:]:

            raise ValueError(
                f"{record_id}: Missing EOS"
            )

        # Next-token prediction requires shifting.

        input_ids = full_ids[:-1]
        target_ids = full_ids[1:]

        if len(input_ids) > self.block_size:

            raise ValueError(
                f"{record_id}: Sequence too long "
                f"({len(input_ids)})"
            )

        # Ignore prompt targets.
        #
        # The final prompt token must predict
        # the first completion token.

        mask_length = prompt_length - 1

        target_ids[:mask_length] = (
            [IGNORE_INDEX] * mask_length
        )

        supervised_tokens = sum(
            token != IGNORE_INDEX
            for token in target_ids
        )

        if supervised_tokens == 0:

            raise ValueError(
                f"{record_id}: No completion targets"
            )

        # Dataset statistics.

        self.total_tokens += len(full_ids)
        self.prompt_tokens += prompt_length
        self.completion_tokens += supervised_tokens

        self.max_length = max(
            self.max_length,
            len(input_ids)
        )

        return {
            "id": record_id,

            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),

            "target_ids": torch.tensor(
                target_ids,
                dtype=torch.long
            ),

            "prompt_length": prompt_length
        }

    def __len__(self):

        return len(self.examples)

    def __getitem__(self, index):

        return self.examples[index]

    def summary(self):

        return {
            "records": len(self),
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "max_length": self.max_length,

            "average_length": round(
                self.total_tokens / len(self),
                2
            )
        }


class InstructionCollator:

    def __init__(self, pad_id):

        self.pad_id = pad_id

    def __call__(self, examples):

        batch_size = len(examples)

        max_length = max(
            len(item["input_ids"])
            for item in examples
        )

        # Input padding uses the tokenizer PAD ID.

        x = torch.full(
            (batch_size, max_length),
            fill_value=self.pad_id,
            dtype=torch.long
        )

        # Target padding must not contribute to loss.

        y = torch.full(
            (batch_size, max_length),
            fill_value=IGNORE_INDEX,
            dtype=torch.long
        )

        for i, item in enumerate(examples):

            length = len(item["input_ids"])

            x[i, :length] = item["input_ids"]
            y[i, :length] = item["target_ids"]

        return x, y


if __name__ == "__main__":

    tokenizer = BPETokenizer(
        model_path="tokenizers/memegpt_mn_bpe.model"
    )

    datasets = {}

    print("=" * 60)
    print("INSTRUCTION DATASET TEST")
    print("=" * 60)

    for split in ["train", "val", "test"]:

        dataset = InstructionDataset(
            file_path=f"data/processed/{split}.jsonl",
            tokenizer=tokenizer,
            block_size=192
        )

        datasets[split] = dataset

        print(f"\n{split.upper()}")

        for key, value in dataset.summary().items():

            print(f"{key}: {value:,}")

    train_dataset = datasets["train"]

    collator = InstructionCollator(
        pad_id=train_dataset.pad_id
    )

    loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collator,
        num_workers=0
    )

    x, y = next(iter(loader))

    print("\n" + "=" * 60)
    print("BATCH TEST")
    print("=" * 60)

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    print("PAD ID:", train_dataset.pad_id)
    print("Ignore index:", IGNORE_INDEX)

    print(
        "Supervised tokens:",
        (y != IGNORE_INDEX).sum().item()
    )

    print(
        "Ignored tokens:",
        (y == IGNORE_INDEX).sum().item()
    )

    print("\n" + "=" * 60)
    print("FIRST EXAMPLE")
    print("=" * 60)

    example = train_dataset[0]

    input_ids = example["input_ids"]
    target_ids = example["target_ids"]

    print("ID:", example["id"])

    print("\nDecoded input:")

    print(
        tokenizer.decode(
            input_ids.tolist()
        )
    )

    valid_targets = target_ids[
        target_ids != IGNORE_INDEX
    ]

    print("\nSupervised completion:")

    print(
        tokenizer.decode(
            valid_targets.tolist()
        )
    )

    print("\nPrompt length:",
          example["prompt_length"])

    print("Input length:", len(input_ids))

    print("Target length:", len(target_ids))

    print("Supervised length:", len(valid_targets))

    print("\nAll datasets loaded successfully.")

