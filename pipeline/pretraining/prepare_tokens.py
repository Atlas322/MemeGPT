
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm


ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_PATH = (
    ROOT / "tokenizers/v3/memegpt_v3_8192.model"
)

INPUT_DIR = ROOT / "data/pretraining/splits"

OUTPUT_DIR = (
    ROOT / "data/pretraining/tokens/v3_8192"
)

DTYPE = np.dtype("<u2")

EOT = "<|endoftext|>"


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def prepare_split(sp, split, eot_id):

    input_path = INPUT_DIR / f"{split}.jsonl"
    output_path = OUTPUT_DIR / f"{split}.bin"
    temporary_path = OUTPUT_DIR / f"{split}.tmp"

    if output_path.exists():
        raise FileExistsError(output_path)

    documents = 0
    text_tokens = 0
    total_tokens = 0
    characters = 0
    max_document_tokens = 0

    min_token_id = sp.get_piece_size()
    max_token_id = 0

    start_time = time.perf_counter()

    with (
        input_path.open(encoding="utf-8") as source,
        temporary_path.open("wb") as target
    ):

        for line in source:

            if not line.strip():
                continue

            item = json.loads(line)

            text = item["text"]

            if not text.strip():
                raise ValueError(
                    f"Empty document: {item['id']}"
                )

            ids = sp.encode(
                text,
                out_type=int
            )

            if not ids:
                raise ValueError(
                    f"No tokens: {item['id']}"
                )

            if sp.unk_id() in ids:
                raise ValueError(
                    f"Unknown token: {item['id']}"
                )

            if sp.pad_id() in ids:
                raise ValueError(
                    f"Unexpected PAD: {item['id']}"
                )

            if eot_id in ids:
                raise ValueError(
                    f"Unexpected EOT: {item['id']}"
                )

            if sp.decode(ids) != text:
                raise ValueError(
                    f"Round-trip error: {item['id']}"
                )

            text_tokens += len(ids)

            max_document_tokens = max(
                max_document_tokens,
                len(ids)
            )

            # Append exactly one document
            # boundary token.

            ids.append(eot_id)

            if min(ids) < 0:
                raise ValueError("Negative token ID")

            if max(ids) >= sp.get_piece_size():
                raise ValueError("Invalid token ID")

            if max(ids) > np.iinfo(DTYPE).max:
                raise OverflowError("uint16 overflow")

            array = np.asarray(
                ids,
                dtype=DTYPE
            )

            array.tofile(target)

            documents += 1
            total_tokens += len(ids)
            characters += len(text)

            min_token_id = min(
                min_token_id,
                min(ids)
            )

            max_token_id = max(
                max_token_id,
                max(ids)
            )

            if documents % 2000 == 0:

                print(
                    f"{split}: "
                    f"{documents:,} documents | "
                    f"{total_tokens:,} tokens"
                )

    if documents == 0:
        raise ValueError("Empty split")

    expected_bytes = (
        total_tokens * DTYPE.itemsize
    )

    if temporary_path.stat().st_size != expected_bytes:
        raise RuntimeError("Binary size mismatch")

    # Verify the binary file using memmap.

    data = np.memmap(
        temporary_path,
        dtype=DTYPE,
        mode="r"
    )

    assert len(data) == total_tokens

    assert int(data[-1]) == eot_id

    eot_count = int(
        np.count_nonzero(data == eot_id)
    )

    assert eot_count == documents

    assert int(data.min()) == min_token_id
    assert int(data.max()) == max_token_id

    del data

    temporary_path.replace(output_path)

    elapsed = time.perf_counter() - start_time

    result = {
        "split": split,

        "documents": documents,

        "characters": characters,

        "text_tokens": text_tokens,

        "document_boundary_tokens": eot_count,

        "total_tokens": total_tokens,

        "max_document_tokens": max_document_tokens,

        "min_token_id": min_token_id,

        "max_token_id": max_token_id,

        "file_bytes": expected_bytes,

        "dtype": DTYPE.str,

        "source_sha256": sha256_file(input_path),

        "binary_sha256": sha256_file(output_path),

        "seconds": round(elapsed, 2)
    }

    print(json.dumps(result, indent=2))

    return result


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sp = spm.SentencePieceProcessor(
        model_file=str(TOKENIZER_PATH)
    )

    vocab_size = sp.get_piece_size()

    eot_id = sp.piece_to_id(EOT)

    assert vocab_size == 8192

    assert sp.id_to_piece(eot_id) == EOT

    assert eot_id != sp.unk_id()

    assert vocab_size <= np.iinfo(DTYPE).max + 1

    # Check for existing outputs before writing.

    for split in ["train", "val", "test"]:

        path = OUTPUT_DIR / f"{split}.bin"

        if path.exists():
            raise FileExistsError(path)

    print("=" * 60)
    print("MEMEGPT V3 TOKEN PREPARATION")
    print("=" * 60)

    print("Vocabulary:", vocab_size)
    print("EOT ID:", eot_id)
    print("PAD ID:", sp.pad_id())
    print("UNK ID:", sp.unk_id())
    print("Data type:", DTYPE.str)

    metadata = {
        "tokenizer": str(
            TOKENIZER_PATH.relative_to(ROOT)
        ),

        "tokenizer_sha256": sha256_file(
            TOKENIZER_PATH
        ),

        "vocab_size": vocab_size,

        "dtype": DTYPE.str,

        "eot_id": eot_id,

        "pad_id": sp.pad_id(),

        "unk_id": sp.unk_id(),

        "splits": {}
    }

    for split in ["train", "val", "test"]:

        print("\nPreparing:", split)

        metadata["splits"][split] = (
            prepare_split(
                sp,
                split,
                eot_id
            )
        )

    metadata_path = OUTPUT_DIR / "metadata.json"

    temporary = metadata_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    temporary.replace(metadata_path)

    print("\n" + "=" * 60)
    print("TOKEN PREPARATION COMPLETED")
    print("=" * 60)

    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()

