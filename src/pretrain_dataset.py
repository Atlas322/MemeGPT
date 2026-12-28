
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR = (
    ROOT / "data/pretraining/tokens/v3_8192"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


class PretrainDataset(Dataset):

    def __init__(
        self,
        split="train",
        block_size=256,
        data_dir=DEFAULT_DATA_DIR,
        verify_checksum=True
    ):

        if split not in ("train", "val", "test"):

            raise ValueError(
                f"Invalid split: {split}"
            )

        if block_size < 1:

            raise ValueError(
                "block_size must be positive"
            )

        self.split = split
        self.block_size = block_size
        self.data_dir = Path(data_dir)

        self.metadata_path = (
            self.data_dir / "metadata.json"
        )

        self.binary_path = (
            self.data_dir / f"{split}.bin"
        )

        # Load dataset metadata.

        with self.metadata_path.open(
            encoding="utf-8"
        ) as f:

            self.metadata = json.load(f)

        self.split_metadata = (
            self.metadata["splits"][split]
        )

        self.vocab_size = (
            self.metadata["vocab_size"]
        )

        self.eot_id = self.metadata["eot_id"]
        self.pad_id = self.metadata["pad_id"]
        self.unk_id = self.metadata["unk_id"]

        self.dtype = np.dtype(
            self.metadata["dtype"]
        )

        if self.dtype.str != "<u2":

            raise ValueError(
                f"Unexpected dtype: {self.dtype}"
            )

        # Verify binary file size.

        expected_bytes = (
            self.split_metadata["total_tokens"]
            * self.dtype.itemsize
        )

        actual_bytes = (
            self.binary_path.stat().st_size
        )

        if actual_bytes != expected_bytes:

            raise ValueError(
                "Binary file size mismatch"
            )

        # Verify file integrity.

        if verify_checksum:

            actual_hash = sha256_file(
                self.binary_path
            )

            expected_hash = (
                self.split_metadata[
                    "binary_sha256"
                ]
            )

            if actual_hash != expected_hash:

                raise ValueError(
                    f"{split}: checksum mismatch"
                )

        # Memory-map the token file.

        self.data = np.memmap(
            self.binary_path,
            dtype=self.dtype,
            mode="r"
        )

        self.total_tokens = len(self.data)

        if self.total_tokens <= block_size:

            raise ValueError(
                "Dataset is too small"
            )

        # Each block requires T + 1 tokens
        # to construct shifted X and Y.

        self.num_blocks = (
            (self.total_tokens - 1)
            // self.block_size
        )

        self.usable_tokens = (
            self.num_blocks
            * self.block_size
        )

        self.remaining_tokens = (
            self.total_tokens
            - 1
            - self.usable_tokens
        )

    def __len__(self):

        return self.num_blocks

    def __getitem__(self, index):

        if index < 0:

            index += self.num_blocks

        if not 0 <= index < self.num_blocks:

            raise IndexError(index)

        start = index * self.block_size

        end = (
            start + self.block_size + 1
        )

        # Convert uint16 storage into int64.
        # PyTorch embeddings require integer IDs.

        tokens = np.array(
            self.data[start:end],
            dtype=np.int64,
            copy=True
        )

        x = torch.from_numpy(
            tokens[:-1]
        )

        y = torch.from_numpy(
            tokens[1:]
        )

        return x, y

    def summary(self):

        return {
            "split": self.split,

            "documents":
                self.split_metadata["documents"],

            "total_tokens":
                self.total_tokens,

            "block_size":
                self.block_size,

            "blocks":
                self.num_blocks,

            "usable_target_tokens":
                self.usable_tokens,

            "unused_tail_targets":
                self.remaining_tokens,

            "target_coverage_percent": round(
                self.usable_tokens
                / (self.total_tokens - 1)
                * 100,
                6
            ),

            "file_bytes":
                self.binary_path.stat().st_size
        }


def create_dataloader(
    dataset,
    batch_size=32,
    shuffle=False,
    seed=42
):

    if batch_size < 1:

        raise ValueError(
            "batch_size must be positive"
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,

        batch_size=batch_size,

        shuffle=shuffle,

        generator=generator,

        num_workers=0,

        drop_last=False,

        pin_memory=False
    )


def main():

    import sentencepiece as spm

    block_size = 256
    batch_size = 32

    print("=" * 60)
    print("MEMEGPT V3 PRETRAIN DATASET TEST")
    print("=" * 60)

    datasets = {}

    for split in ["train", "val", "test"]:

        dataset = PretrainDataset(
            split=split,
            block_size=block_size
        )

        datasets[split] = dataset

        print(f"\n{split.upper()}")

        for key, value in dataset.summary().items():

            print(f"{key}: {value}")

        # Check the first and last block.

        for index in [0, len(dataset) - 1]:

            x, y = dataset[index]

            assert x.shape == (block_size,)
            assert y.shape == (block_size,)

            assert x.dtype == torch.long
            assert y.dtype == torch.long

            assert torch.equal(
                x[1:],
                y[:-1]
            )

            assert x.min().item() >= 0
            assert y.min().item() >= 0

            assert x.max().item() < dataset.vocab_size
            assert y.max().item() < dataset.vocab_size

            assert not (
                x == dataset.pad_id
            ).any().item()

            assert not (
                y == dataset.pad_id
            ).any().item()

            assert not (
                x == dataset.unk_id
            ).any().item()

            assert not (
                y == dataset.unk_id
            ).any().item()

        print("Block validation: PASS")

    train = datasets["train"]

    # Adjacent blocks must preserve the
    # next-token prediction boundary.

    x0, y0 = train[0]
    x1, y1 = train[1]

    assert y0[-1].item() == x1[0].item()

    print("\nAdjacent block boundary: PASS")

    # Verify tokenizer integrity.

    tokenizer_path = (
        ROOT / train.metadata["tokenizer"]
    )

    assert sha256_file(tokenizer_path) == (
        train.metadata["tokenizer_sha256"]
    )

    sp = spm.SentencePieceProcessor(
        model_file=str(tokenizer_path)
    )

    assert sp.get_piece_size() == (
        train.vocab_size
    )

    print("Tokenizer checksum: PASS")

    # Test DataLoader.

    loader = create_dataloader(
        train,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )

    x, y = next(iter(loader))

    assert x.shape == (
        batch_size,
        block_size
    )

    assert y.shape == x.shape

    assert torch.equal(
        x[:, 1:],
        y[:, :-1]
    )

    print("\n" + "=" * 60)
    print("BATCH TEST")
    print("=" * 60)

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    print("Input dtype:", x.dtype)
    print("Target dtype:", y.dtype)

    print("Tokens per batch:", x.numel())

    print(
        "Steps per epoch:",
        len(loader)
    )

    print(
        "EOT tokens in batch:",
        (x == train.eot_id).sum().item()
    )

    print("Target shifting: PASS")

    # Verify deterministic shuffling.

    loader2 = create_dataloader(
        train,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )

    x2, y2 = next(iter(loader2))

    assert torch.equal(x, x2)
    assert torch.equal(y, y2)

    print("Deterministic shuffle: PASS")

    # Inspect the first training block.

    print("\n" + "=" * 60)
    print("DECODED TRAINING SAMPLE")
    print("=" * 60)

    print(
        sp.decode(
            train[0][0].tolist()
        )
    )

    print("\n" + "=" * 60)
    print("ALL PRETRAIN DATASET TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

