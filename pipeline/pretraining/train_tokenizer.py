
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import sentencepiece as spm


ROOT = Path(__file__).resolve().parents[2]

CORPUS_DIR = ROOT / "data/pretraining/splits"
MEME_DIR = ROOT / "data/processed"

OUTPUT_DIR = ROOT / "tokenizers/v3"

REPORT_DIR = ROOT / "data/pretraining/reports"

VOCAB_SIZES = [4096, 8192, 16384]

SEED = 42

MARKERS = [
    "<BOS>",
    "<EOS>",
    "<|endoftext|>",
    "<INSTRUCTION>",
    "<TOPIC>",
    "<STYLE>",
    "<TEMPLATE>",
    "[PHONE]",
    "[ID_NUMBER]",
]

MARKERS += [
    f"<CAPTION_{i}>"
    for i in range(1, 6)
]


# ==========================================
# JSONL reader
# ==========================================

def read_jsonl(path):

    with Path(path).open(
        encoding="utf-8"
    ) as f:

        for line in f:

            if line.strip():

                yield json.loads(line)


# ==========================================
# File checksum
# ==========================================

def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# Special tokens
# ==========================================

def get_symbols():

    template_ids = sorted({
        str(item["template_id"])

        for item in read_jsonl(
            MEME_DIR / "train.jsonl"
        )
    })

    symbols = (
        MARKERS
        + template_ids
        + ["\n"]
    )

    assert len(symbols) == len(set(symbols))

    return symbols, template_ids


# ==========================================
# Training sentence iterator
# ==========================================

def sentence_iterator():

    paths = [
        CORPUS_DIR / "train.jsonl",
        MEME_DIR / "train.jsonl"
    ]

    for path in paths:

        for item in read_jsonl(path):

            text = item["text"]

            if not text.strip():
                continue

            # Keep individual training units
            # reasonably small.
            #
            # Newline remains a reserved symbol.

            for line in text.splitlines():

                if not line.strip():
                    continue

                # Bound individual sentence size.

                for start in range(
                    0, len(line), 1000
                ):

                    chunk = line[
                        start:start + 1000
                    ]

                    if chunk.strip():

                        yield chunk


# ==========================================
# Train one tokenizer
# ==========================================

def train_tokenizer(vocab_size, symbols):

    prefix = (
        OUTPUT_DIR
        / f"memegpt_v3_{vocab_size}"
    )

    model_path = prefix.with_suffix(".model")
    vocab_path = prefix.with_suffix(".vocab")

    if model_path.exists() or vocab_path.exists():

        raise FileExistsError(
            f"Tokenizer already exists: {prefix}"
        )

    print("\n" + "=" * 60)

    print("TRAINING TOKENIZER")
    print("Target vocabulary:", vocab_size)

    start_time = time.perf_counter()

    spm.SentencePieceTrainer.train(

        sentence_iterator=sentence_iterator(),

        model_prefix=str(prefix),

        model_type="bpe",

        vocab_size=vocab_size,

        character_coverage=1.0,

        byte_fallback=True,

        unk_id=0,
        pad_id=1,

        # BOS and EOS are explicit textual
        # user-defined markers.

        bos_id=-1,
        eos_id=-1,

        user_defined_symbols=symbols,

        normalization_rule_name="identity",

        remove_extra_whitespaces=False,

        add_dummy_prefix=True,

        split_digits=False,

        hard_vocab_limit=False,

        input_sentence_size=0,

        shuffle_input_sentence=False,

        max_sentence_length=8192,

        num_threads=4,

        minloglevel=1
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    sp = spm.SentencePieceProcessor(
        model_file=str(model_path)
    )

    print("Actual vocabulary:", sp.get_piece_size())

    print(
        "Training seconds:",
        round(elapsed, 2)
    )

    return sp, model_path, elapsed


# ==========================================
# Special token validation
# ==========================================

def validate_symbols(sp, symbols):

    failures = []

    for symbol in symbols:

        pieces = sp.encode(
            symbol,
            out_type=str
        )

        if pieces not in (
            [symbol],
            ["▁", symbol]
        ):

            failures.append({
                "symbol": symbol,
                "pieces": pieces
            })

    return failures


# ==========================================
# Dataset benchmark
# ==========================================

def benchmark_dataset(
    sp,
    path,
    instruction=False
):

    documents = 0
    characters = 0
    words = 0
    total_tokens = 0

    unknown_tokens = 0
    roundtrip_errors = 0
    boundary_errors = 0

    lengths = []

    for item in read_jsonl(path):

        text = item["text"]

        ids = sp.encode(
            text,
            out_type=int
        )

        documents += 1
        characters += len(text)
        words += len(text.split())

        total_tokens += len(ids)

        lengths.append(len(ids))

        unknown_tokens += ids.count(
            sp.unk_id()
        )

        if sp.decode(ids) != text:

            roundtrip_errors += 1

        if instruction:

            prompt_ids = sp.encode(
                item["prompt"],
                out_type=int
            )

            if (
                ids[:len(prompt_ids)]
                != prompt_ids
            ):

                boundary_errors += 1

    if documents == 0:

        raise ValueError(
            f"Empty dataset: {path}"
        )

    lengths.sort()

    return {
        "documents": documents,

        "characters": characters,

        "words": words,

        "tokens": total_tokens,

        "characters_per_token": round(
            characters / max(total_tokens, 1),
            4
        ),

        "tokens_per_word": round(
            total_tokens / max(words, 1),
            4
        ),

        "average_length": round(
            total_tokens / documents,
            2
        ),

        "p95_length": lengths[
            int(0.95 * (len(lengths) - 1))
        ],

        "max_length": max(lengths),

        "over_192": sum(
            n > 192 for n in lengths
        ),

        "over_256": sum(
            n > 256 for n in lengths
        ),

        "unknown_tokens": unknown_tokens,

        "roundtrip_errors": roundtrip_errors,

        "prompt_boundary_errors": (
            boundary_errors
        )
    }


# ==========================================
# Vocabulary parameter cost
# ==========================================

def vocabulary_cost(vocab_size):

    return {

        str(d): vocab_size * (2 * d + 1)

        for d in [128, 192, 256]

    }


# ==========================================
# Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vocab",
        nargs="+",
        type=int,
        default=VOCAB_SIZES
    )

    args = parser.parse_args()

    random.seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    symbols, template_ids = get_symbols()

    print("Special symbols:", len(symbols))
    print("Template IDs:", len(template_ids))

    training_files = [
        CORPUS_DIR / "train.jsonl",
        MEME_DIR / "train.jsonl"
    ]

    report = {
        "seed": SEED,

        "training_files": {

            str(path.relative_to(ROOT)):
                sha256_file(path)

            for path in training_files
        },

        "special_symbols": symbols,

        "template_ids": template_ids,

        "tokenizers": {}
    }

    # Include v2 tokenizer as a reference.

    baseline_path = (
        ROOT
        / "tokenizers/memegpt_mn_bpe.model"
    )

    baseline = spm.SentencePieceProcessor(
        model_file=str(baseline_path)
    )

    candidates = [
        ("v2_baseline", baseline,
         baseline_path, 0.0)
    ]

    for vocab_size in args.vocab:

        sp, path, elapsed = train_tokenizer(
            vocab_size,
            symbols
        )

        candidates.append((
            f"v3_{vocab_size}",
            sp,
            path,
            elapsed
        ))

    # Test set is intentionally not used
    # for tokenizer selection.

    for name, sp, path, elapsed in candidates:

        print("\n" + "=" * 60)
        print("BENCHMARK:", name)
        print("=" * 60)

        result = {
            "model": str(
                path.relative_to(ROOT)
            ),

            "sha256": sha256_file(path),

            "vocab_size": sp.get_piece_size(),

            "training_seconds": round(
                elapsed, 2
            ),

            "symbol_failures": validate_symbols(
                sp,
                symbols
            ),

            "vocabulary_parameters":
                vocabulary_cost(
                    sp.get_piece_size()
                ),

            "corpus": {},

            "memes": {}
        }

        for split in ["train", "val"]:

            corpus_stats = benchmark_dataset(
                sp,
                CORPUS_DIR / f"{split}.jsonl"
            )

            meme_stats = benchmark_dataset(
                sp,
                MEME_DIR / f"{split}.jsonl",
                instruction=True
            )

            result["corpus"][split] = (
                corpus_stats
            )

            result["memes"][split] = (
                meme_stats
            )

            print(f"\n{split.upper()}")

            print(
                "Corpus tokens:",
                f"{corpus_stats['tokens']:,}"
            )

            print(
                "Characters/token:",
                corpus_stats[
                    "characters_per_token"
                ]
            )

            print(
                "Meme tokens:",
                f"{meme_stats['tokens']:,}"
            )

            print(
                "Meme average length:",
                meme_stats["average_length"]
            )

            print(
                "Meme max length:",
                meme_stats["max_length"]
            )

            print(
                "Round-trip errors:",
                corpus_stats["roundtrip_errors"]
                + meme_stats["roundtrip_errors"]
            )

            print(
                "Prompt boundary errors:",
                meme_stats[
                    "prompt_boundary_errors"
                ]
            )

            print(
                "Unknown tokens:",
                corpus_stats["unknown_tokens"]
                + meme_stats["unknown_tokens"]
            )

        result["sample_tokenization"] = {}

        samples = [

            "Монгол Улсын боловсролын тогтолцоо",

            "Би шалгалтандаа бэлдээгүй байна.",

            "Программист production дээр bug засав.",

            "Өнөөдөр цалин буух болов уу?",

            "Хүүхдүүд сургуульдаа явж байна."

        ]

        for text in samples:

            result["sample_tokenization"][text] = (
                sp.encode(
                    text,
                    out_type=str
                )
            )

        print(
            "\nSymbol failures:",
            len(result["symbol_failures"])
        )

        report["tokenizers"][name] = result

    report_path = (
        REPORT_DIR
        / "tokenizer_v3_report.json"
    )

    temporary = report_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    temporary.replace(report_path)

    print("\n" + "=" * 60)
    print("TOKENIZER EXPERIMENT COMPLETED")
    print("=" * 60)

    print("Report:", report_path)

    failures = []

    for name, result in report[
        "tokenizers"
    ].items():

        if name == "v2_baseline":
            continue

        if result["symbol_failures"]:

            failures.append(
                f"{name}: invalid special symbols"
            )

        for category in ["corpus", "memes"]:

            for split, stats in result[
                category
            ].items():

                for key in [
                    "unknown_tokens",
                    "roundtrip_errors",
                    "prompt_boundary_errors"
                ]:

                    if stats[key] != 0:

                        failures.append(
                            f"{name}/{category}/"
                            f"{split}: {key}"
                        )

    if failures:

        for failure in failures:

            print("FAIL:", failure)

        raise SystemExit(1)

    print("All new tokenizer checks passed.")


if __name__ == "__main__":
    main()

