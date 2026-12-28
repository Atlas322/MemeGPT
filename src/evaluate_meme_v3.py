
import argparse
import hashlib
import json
import math
import random
import re
import time
import unicodedata

from collections import Counter
from pathlib import Path

import sentencepiece as spm

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from generate_meme_v3 import (
    MemeGeneratorV3,
    CHECKPOINTS
)

from train_pretrain import atomic_json


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"

OUTPUT_DIR = ROOT / "outputs/v3/evaluation"

IGNORE_INDEX = -100

COMPONENTS = [
    "structure",
    "topic",
    "style",
    "template",
    "caption"
]

COMPONENT_IDS = {
    name: i
    for i, name in enumerate(COMPONENTS)
}


# ==========================================
# Utilities
# ==========================================

def load_jsonl(path):

    with Path(path).open(
        encoding="utf-8"
    ) as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def normalize_text(text):

    text = unicodedata.normalize(
        "NFKC", text
    )

    return " ".join(
        text.casefold().split()
    )


def caption_key(captions):

    return tuple(
        normalize_text(caption)
        for caption in captions
    )


def percent(count, denominator):

    if denominator == 0:
        return None

    return count / denominator * 100


# ==========================================
# SentencePiece compatibility
# ==========================================

def encode_proto(tokenizer, text):

    # New SentencePiece API.

    try:

        return tokenizer.encode(
            text,
            return_type="proto"
        )

    except (TypeError, ValueError) as error:

        # Compatibility with older versions.

        try:

            return tokenizer.encode(
                text,
                out_type="immutable_proto"
            )

        except (TypeError, ValueError):

            raise RuntimeError(
                "Unsupported SentencePiece proto API"
            ) from error


def detect_offset_mode(tokenizer):

    # Include Cyrillic, ASCII and newline
    # to distinguish byte and character offsets.

    text = "Монгол хэл\nAI инженер"

    proto = encode_proto(
        tokenizer,
        text
    )

    pieces = list(proto.pieces)

    if not pieces:

        raise RuntimeError(
            "SentencePiece returned no pieces"
        )

    final_offset = max(
        int(piece.end)
        for piece in pieces
    )

    char_length = len(text)

    byte_length = len(
        text.encode("utf-8")
    )

    if final_offset == char_length:

        mode = "character"

    elif final_offset == byte_length:

        mode = "byte"

    else:

        raise RuntimeError(
            "Unable to determine offset mode: "
            f"offset={final_offset}, "
            f"chars={char_length}, "
            f"bytes={byte_length}"
        )

    print("\nTOKENIZER OFFSET TEST")

    print(
        "SentencePiece version:",
        spm.__version__
    )

    print("Characters:", char_length)
    print("UTF-8 bytes:", byte_length)
    print("Final offset:", final_offset)
    print("Offset mode:", mode)

    print("Offset detection: PASS")

    return mode


def convert_offset(
    text,
    character_offset,
    offset_mode
):

    if offset_mode == "character":

        return character_offset

    if offset_mode == "byte":

        return len(
            text[:character_offset]
            .encode("utf-8")
        )

    raise ValueError(
        f"Unknown offset mode: {offset_mode}"
    )


# ==========================================
# Completion component spans
# ==========================================

def completion_spans(completion):

    spans = []

    pattern = re.compile(
        r"^<(TOPIC|STYLE|TEMPLATE|CAPTION_\d+)>"
        r"[ \t]+([^\r\n]+)",
        re.MULTILINE
    )

    fields = Counter()

    for match in pattern.finditer(
        completion
    ):

        field = match.group(1)

        fields[field] += 1

        component = (
            "caption"
            if field.startswith("CAPTION_")
            else field.lower()
        )

        start, end = match.span(2)

        spans.append((
            start,
            end,
            COMPONENT_IDS[component]
        ))

    for field in [
        "TOPIC",
        "STYLE",
        "TEMPLATE"
    ]:

        if fields[field] != 1:

            raise ValueError(
                f"Invalid field count: {field}"
            )

    if not any(
        field.startswith("CAPTION_")
        for field in fields
    ):

        raise ValueError(
            "Completion contains no captions"
        )

    return spans


# ==========================================
# Encode diagnostic example
# ==========================================

def encode_example(
    tokenizer,
    prompt,
    completion,
    block_size,
    offset_mode
):

    text = prompt + completion

    prompt_ids = tokenizer.encode(
        prompt,
        out_type=int
    )

    proto = encode_proto(
        tokenizer,
        text
    )

    pieces = list(proto.pieces)

    ids = [
        int(piece.id)
        for piece in pieces
    ]

    normal_ids = tokenizer.encode(
        text,
        out_type=int
    )

    if ids != normal_ids:

        raise ValueError(
            "Proto token IDs mismatch"
        )

    prompt_length = len(prompt_ids)

    if prompt_length < 1:

        raise ValueError(
            "Empty tokenized prompt"
        )

    if ids[:prompt_length] != prompt_ids:

        raise ValueError(
            "Prompt boundary mismatch"
        )

    if tokenizer.decode(ids) != text:

        raise ValueError(
            "Round-trip mismatch"
        )

    if len(ids) - 1 > block_size:

        raise ValueError(
            "Sequence exceeds context"
        )

    if len(ids) <= prompt_length:

        raise ValueError(
            "Empty completion"
        )

    if tokenizer.unk_id() in ids:

        raise ValueError(
            "Unknown token detected"
        )

    if tokenizer.pad_id() in ids:

        raise ValueError(
            "Unexpected PAD token"
        )

    # Convert completion-relative character
    # spans to full-text token offsets.

    spans = []

    for start, end, component in (
        completion_spans(completion)
    ):

        absolute_start = (
            len(prompt) + start
        )

        absolute_end = (
            len(prompt) + end
        )

        spans.append((
            convert_offset(
                text,
                absolute_start,
                offset_mode
            ),

            convert_offset(
                text,
                absolute_end,
                offset_mode
            ),

            component
        ))

    x = ids[:-1]
    y = ids[1:]

    component_labels = []

    # y[t] corresponds to pieces[t + 1].

    for index, piece in enumerate(
        pieces[1:],
        start=1
    ):

        if index < prompt_length:

            component_labels.append(
                IGNORE_INDEX
            )

            continue

        component = COMPONENT_IDS[
            "structure"
        ]

        begin = int(piece.begin)
        end = int(piece.end)

        for start, stop, label in spans:

            if (
                begin < stop
                and end > start
            ):

                component = label
                break

        component_labels.append(
            component
        )

    mask_length = prompt_length - 1

    y[:mask_length] = (
        [IGNORE_INDEX] * mask_length
    )

    x = torch.tensor(
        x,
        dtype=torch.long
    )

    y = torch.tensor(
        y,
        dtype=torch.long
    )

    labels = torch.tensor(
        component_labels,
        dtype=torch.long
    )

    # Validate target alignment.

    if not (
        x.shape == y.shape == labels.shape
    ):

        raise ValueError(
            "Tensor alignment mismatch"
        )

    if not torch.equal(
        y == IGNORE_INDEX,
        labels == IGNORE_INDEX
    ):

        raise ValueError(
            "Component mask mismatch"
        )

    supervised = (
        y != IGNORE_INDEX
    ).sum().item()

    if supervised != len(ids) - prompt_length:

        raise ValueError(
            "Supervised token count mismatch"
        )

    if not (
        labels == COMPONENT_IDS["caption"]
    ).any().item():

        raise ValueError(
            "No caption tokens detected"
        )

    return {
        "x": x,
        "y": y,
        "components": labels,

        "prompt_length": prompt_length,

        "completion_ids":
            ids[prompt_length:]
    }


# ==========================================
# Diagnostic collator
# ==========================================

class DiagnosticCollator:

    def __init__(self, pad_id):

        self.pad_id = pad_id

    def __call__(self, examples):

        batch_size = len(examples)

        length = max(
            len(item["x"])
            for item in examples
        )

        x = torch.full(
            (batch_size, length),
            self.pad_id,
            dtype=torch.long
        )

        y = torch.full(
            (batch_size, length),
            IGNORE_INDEX,
            dtype=torch.long
        )

        components = torch.full(
            (batch_size, length),
            IGNORE_INDEX,
            dtype=torch.long
        )

        for i, item in enumerate(
            examples
        ):

            n = len(item["x"])

            x[i, :n] = item["x"]
            y[i, :n] = item["y"]

            components[i, :n] = (
                item["components"]
            )

        if not torch.equal(
            y == IGNORE_INDEX,
            components == IGNORE_INDEX
        ):

            raise ValueError(
                "Batch mask mismatch"
            )

        return x, y, components


# ==========================================
# Build diagnostic datasets
# ==========================================

def build_diagnostic_datasets(
    generator,
    records,
    seed,
    offset_mode
):

    tokenizer = generator.tokenizer

    block_size = (
        generator.config.block_size
    )

    rng = random.Random(seed)

    correct = []
    shuffled = []

    prompt_lengths = [
        len(tokenizer.encode(
            record["prompt"],
            out_type=int
        ))
        for record in records
    ]

    length_differences = []

    for index, record in enumerate(
        records
    ):

        candidates = [
            i
            for i, other in enumerate(records)
            if i != index
            and other["topic"] != record["topic"]
            and other["prompt"] != record["prompt"]
        ]

        if not candidates:

            raise ValueError(
                "No different-topic prompt"
            )

        original_length = (
            prompt_lengths[index]
        )

        # Randomize ties, then prioritize
        # equal-length prompts.

        rng.shuffle(candidates)

        candidates.sort(
            key=lambda i: abs(
                prompt_lengths[i]
                - original_length
            )
        )

        original = encode_example(
            tokenizer,
            record["prompt"],
            record["completion"],
            block_size,
            offset_mode
        )

        alternative = None

        selected_candidate = None

        original_labels = (
            original["components"][
                original["components"]
                != IGNORE_INDEX
            ]
        )

        for candidate in candidates:

            try:

                encoded = encode_example(
                    tokenizer,
                    records[candidate]["prompt"],
                    record["completion"],
                    block_size,
                    offset_mode
                )

            except ValueError:

                continue

            alternative_labels = (
                encoded["components"][
                    encoded["components"]
                    != IGNORE_INDEX
                ]
            )

            # Both conditions must have
            # exactly the same target tokens.

            if (
                encoded["completion_ids"]
                == original["completion_ids"]
                and torch.equal(
                    alternative_labels,
                    original_labels
                )
            ):

                alternative = encoded

                selected_candidate = candidate

                break

        if alternative is None:

            raise RuntimeError(
                "No compatible shuffled prompt: "
                f"{record['id']}"
            )

        correct.append(original)

        shuffled.append(alternative)

        length_differences.append(
            abs(
                prompt_lengths[selected_candidate]
                - original_length
            )
        )

    matching_lengths = sum(
        difference == 0
        for difference in length_differences
    )

    pairing_report = {
        "records": len(records),

        "identical_prompt_lengths":
            matching_lengths,

        "identical_prompt_length_percent":
            percent(
                matching_lengths,
                len(records)
            ),

        "mean_prompt_length_difference":
            sum(length_differences)
            / len(records),

        "max_prompt_length_difference":
            max(length_differences)
    }

    print("\nPROMPT PAIRING")

    print(json.dumps(
        pairing_report,
        indent=2
    ))

    print(
        "Completion token alignment: PASS"
    )

    return (
        correct,
        shuffled,
        pairing_report
    )


# ==========================================
# Inspect component classification
# ==========================================

def inspect_components(
    generator,
    example
):

    tokenizer = generator.tokenizer

    print("\nCOMPONENT ALIGNMENT TEST")

    total = 0

    for name in COMPONENTS:

        mask = (
            example["components"]
            == COMPONENT_IDS[name]
        )

        ids = example["y"][mask].tolist()

        total += len(ids)

        pieces = [
            tokenizer.id_to_piece(token_id)
            for token_id in ids
        ]

        print(
            f"\n{name.upper()} "
            f"({len(ids)} tokens)"
        )

        print(pieces)

    expected = (
        example["y"] != IGNORE_INDEX
    ).sum().item()

    if total != expected:

        raise RuntimeError(
            "Component count mismatch"
        )

    print("\nSupervised tokens:", expected)

    print("Classified tokens:", total)

    print("Component alignment: PASS")


# ==========================================
# Teacher-forced evaluation
# ==========================================

@torch.inference_mode()
def evaluate_components(
    generator,
    examples,
    batch_size
):

    loader = DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=DiagnosticCollator(
            generator.tokenizer.pad_id()
        )
    )

    model = generator.model
    device = generator.device

    model.eval()

    stats = {
        name: {
            "loss_sum": 0.0,
            "tokens": 0,
            "correct": 0
        }
        for name in COMPONENTS
    }

    expected_tokens = 0

    for x, y, components in loader:

        x = x.to(device)
        y = y.to(device)

        components = components.to(
            device
        )

        valid = y != IGNORE_INDEX

        expected_tokens += (
            valid.sum().item()
        )

        logits, _ = model(x)

        token_losses = F.cross_entropy(
            logits.reshape(
                -1,
                logits.size(-1)
            ),

            y.reshape(-1),

            ignore_index=IGNORE_INDEX,

            reduction="none"
        ).reshape_as(y)

        if not torch.isfinite(
            token_losses[valid]
        ).all().item():

            raise RuntimeError(
                "Non-finite component loss"
            )

        predictions = logits.argmax(
            dim=-1
        )

        for name in COMPONENTS:

            mask = (
                components
                == COMPONENT_IDS[name]
            )

            count = mask.sum().item()

            if count == 0:
                continue

            stats[name]["tokens"] += count

            stats[name]["loss_sum"] += (
                token_losses[mask]
                .sum().item()
            )

            stats[name]["correct"] += (
                predictions[mask]
                == y[mask]
            ).sum().item()

    total_loss = sum(
        item["loss_sum"]
        for item in stats.values()
    )

    total_tokens = sum(
        item["tokens"]
        for item in stats.values()
    )

    total_correct = sum(
        item["correct"]
        for item in stats.values()
    )

    if total_tokens != expected_tokens:

        raise RuntimeError(
            "Overall component count mismatch"
        )

    if total_tokens == 0:

        raise RuntimeError(
            "No evaluation tokens"
        )

    report = {}

    for name, item in stats.items():

        count = item["tokens"]

        if count == 0:

            report[name] = {
                "tokens": 0,
                "loss": None,
                "perplexity": None,
                "accuracy_percent": None,
                "token_share_percent": 0.0
            }

            continue

        loss = item["loss_sum"] / count

        report[name] = {
            "tokens": count,

            "loss": loss,

            "perplexity": math.exp(loss),

            "accuracy_percent":
                percent(
                    item["correct"],
                    count
                ),

            "token_share_percent":
                percent(
                    count,
                    total_tokens
                )
        }

    average_loss = (
        total_loss / total_tokens
    )

    report["overall"] = {
        "tokens": total_tokens,

        "loss": average_loss,

        "perplexity":
            math.exp(average_loss),

        "accuracy_percent":
            percent(
                total_correct,
                total_tokens
            )
    }

    return report


# ==========================================
# Prompt sensitivity
# ==========================================

def compare_prompt_losses(
    correct,
    shuffled
):

    result = {}

    for name in [
        *COMPONENTS,
        "overall"
    ]:

        if (
            correct[name]["tokens"]
            != shuffled[name]["tokens"]
        ):

            raise ValueError(
                f"Token count mismatch: {name}"
            )

        a = correct[name]["loss"]
        b = shuffled[name]["loss"]

        if a is None or b is None:

            result[name] = None
            continue

        result[name] = {
            "correct_prompt_loss": a,

            "shuffled_prompt_loss": b,

            "delta": b - a,

            "relative_increase_percent":
                (b - a) / a * 100
                if a > 0
                else None
        }

    return result


# ==========================================
# Generation evaluation
# ==========================================

def evaluate_generation(
    generator,
    records,
    train_records,
    temperature,
    top_k,
    seed,
    output_path
):

    train_keys = {
        (
            str(item["template_id"]),
            caption_key(item["captions"])
        )
        for item in train_records
    }

    train_caption_keys = {
        caption_key(item["captions"])
        for item in train_records
    }

    valid = 0
    eos_count = 0

    generation_failures = 0

    topic_correct = 0
    style_correct = 0
    template_correct = 0

    exact_copies = 0
    caption_only_copies = 0

    repeated_captions = 0
    renderer_ready = 0

    unique_outputs = set()

    templates = Counter()
    errors = Counter()

    total_generated_tokens = 0
    total_generation_seconds = 0.0

    latencies = []

    per_topic = {}

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for index, record in enumerate(
            records
        ):

            sample_seed = seed + index

            torch.manual_seed(
                sample_seed
            )

            topic = record["topic"]

            topic_stats = per_topic.setdefault(
                topic,
                {
                    "records": 0,
                    "valid": 0,
                    "topic_correct": 0
                }
            )

            topic_stats["records"] += 1

            reference = {
                "id": record["id"],

                "topic": topic,

                "style": record["style"],

                "template_id":
                    str(record["template_id"]),

                "captions":
                    record["captions"]
            }

            try:

                result = generator.generate(
                    instruction=record["instruction"],

                    temperature=temperature,

                    top_k=top_k,

                    max_new_tokens=120
                )

            except (ValueError, RuntimeError) as error:

                # Do not silently hide system
                # resource or device failures.

                message = str(error).lower()

                if any(
                    keyword in message
                    for keyword in [
                        "out of memory",
                        "mps backend",
                        "device-side",
                        "metal error"
                    ]
                ):

                    raise

                generation_failures += 1

                errors[
                    "generation_exception"
                ] += 1

                failure = {
                    "valid": False,

                    "instruction":
                        record["instruction"],

                    "initialization":
                        generator.initialization,

                    "reference": reference,

                    "seed": sample_seed,

                    "errors": [
                        str(error)
                    ]
                }

                f.write(
                    json.dumps(
                        failure,
                        ensure_ascii=False
                    ) + "\n"
                )

                continue

            generation = result["generation"]

            eos_count += int(
                generation["stopped_by_eos"]
            )

            total_generated_tokens += (
                generation["generated_tokens"]
            )

            total_generation_seconds += (
                generation["seconds"]
            )

            latencies.append(
                generation["seconds"]
            )

            result["reference"] = reference

            result["seed"] = sample_seed

            result["exact_training_copy"] = None

            result[
                "caption_only_training_copy"
            ] = None

            if result["valid"]:

                valid += 1

                topic_stats["valid"] += 1

                topic_match = (
                    result["topic"] == topic
                )

                topic_correct += int(
                    topic_match
                )

                topic_stats["topic_correct"] += (
                    int(topic_match)
                )

                style_correct += int(
                    result["style"]
                    == record["style"]
                )

                template_correct += int(
                    result["template_id"]
                    == str(record["template_id"])
                )

                captions = caption_key(
                    result["captions"]
                )

                key = (
                    result["template_id"],
                    captions
                )

                unique_outputs.add(key)

                templates[
                    result["template_id"]
                ] += 1

                is_copy = key in train_keys

                caption_copy = (
                    captions
                    in train_caption_keys
                )

                exact_copies += int(
                    is_copy
                )

                caption_only_copies += int(
                    caption_copy
                )

                result[
                    "exact_training_copy"
                ] = is_copy

                result[
                    "caption_only_training_copy"
                ] = caption_copy

                repeated_captions += int(
                    len(set(captions))
                    < len(captions)
                )

                renderer_ready += int(
                    result["renderer_ready"]
                )

            else:

                errors.update(
                    result["errors"]
                )

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

            if (index + 1) % 50 == 0:

                print(
                    f"Generated "
                    f"{index + 1}/{len(records)}"
                )

    n = len(records)

    completed = len(latencies)

    latencies.sort()

    for item in per_topic.values():

        item["format_accuracy_percent"] = (
            percent(
                item["valid"],
                item["records"]
            )
        )

        item["topic_agreement_percent"] = (
            percent(
                item["topic_correct"],
                item["records"]
            )
        )

    return {
        "records": n,

        "valid_outputs": valid,

        "completed_generations":
            completed,

        "generation_failures":
            generation_failures,

        "format_accuracy_percent":
            percent(valid, n),

        "eos_rate_percent":
            percent(eos_count, n),

        "topic_agreement_percent":
            percent(topic_correct, n),

        "style_agreement_percent":
            percent(style_correct, n),

        "template_agreement_percent":
            percent(template_correct, n),

        "exact_copy_rate_percent":
            percent(exact_copies, valid),

        "caption_only_copy_rate_percent":
            percent(caption_only_copies, valid),

        "exact_novelty_percent":
            percent(valid - exact_copies, valid),

        "diversity_percent":
            percent(len(unique_outputs), valid),

        "repeated_caption_rate_percent":
            percent(repeated_captions, valid),

        "renderer_ready_percent":
            percent(renderer_ready, n),

        "unique_templates":
            len(templates),

        "template_coverage_percent":
            percent(
                len(templates),
                len(generator.allowed_templates)
            ),

        "template_distribution":
            dict(templates.most_common()),

        "mean_generated_tokens":
            total_generated_tokens / completed
            if completed
            else None,

        "mean_latency_seconds":
            sum(latencies) / completed
            if completed
            else None,

        "p95_latency_seconds":
            latencies[
                max(
                    0,
                    math.ceil(completed * 0.95) - 1
                )
            ]
            if completed
            else None,

        "generation_tokens_per_second":
            total_generated_tokens
            / total_generation_seconds
            if total_generation_seconds > 0
            else None,

        "errors": dict(errors),

        "per_topic": per_topic
    }


# ==========================================
# Checkpoint verification
# ==========================================

def verify_checkpoint(
    initialization,
    generator
):

    checkpoint_path = (
        CHECKPOINTS[initialization]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    fingerprint = checkpoint[
        "dataset_fingerprint"
    ]

    for split in ["train", "val"]:

        digest = sha256_file(
            DATA_DIR / f"{split}.jsonl"
        )

        if digest != fingerprint[split]:

            raise ValueError(
                f"{split} dataset mismatch"
            )

    tokenizer_hash = hashlib.sha256(
        generator.tokenizer
        .serialized_model_proto()
    ).hexdigest()

    expected_hash = hashlib.sha256(
        checkpoint["tokenizer_proto"]
    ).hexdigest()

    if tokenizer_hash != expected_hash:

        raise ValueError(
            "Checkpoint tokenizer mismatch"
        )

    report = {
        "checkpoint":
            str(checkpoint_path),

        "checkpoint_sha256":
            sha256_file(checkpoint_path),

        "validation_loss":
            checkpoint["val_loss"],

        "tokenizer_sha256":
            expected_hash
    }

    print(
        "Checkpoint and dataset integrity: PASS"
    )

    return report


# ==========================================
# Print compact results
# ==========================================

def print_component_report(report):

    print("\nCOMPONENT LOSS")

    print(
        f"{'Component':12s} | "
        f"{'Tokens':>8s} | "
        f"{'Loss':>10s} | "
        f"{'Accuracy':>10s}"
    )

    print("-" * 55)

    for name, item in report.items():

        loss = item["loss"]

        accuracy = item[
            "accuracy_percent"
        ]

        loss_text = (
            f"{loss:.6f}"
            if loss is not None
            else "N/A"
        )

        accuracy_text = (
            f"{accuracy:.2f}%"
            if accuracy is not None
            else "N/A"
        )

        print(
            f"{name:12s} | "
            f"{item['tokens']:8d} | "
            f"{loss_text:>10s} | "
            f"{accuracy_text:>10s}"
        )


def print_sensitivity_report(report):

    print("\nPROMPT SENSITIVITY")

    print(
        f"{'Component':12s} | "
        f"{'Correct':>10s} | "
        f"{'Shuffled':>10s} | "
        f"{'Delta':>10s}"
    )

    print("-" * 55)

    for name, item in report.items():

        if item is None:
            continue

        print(
            f"{name:12s} | "
            f"{item['correct_prompt_loss']:10.6f} | "
            f"{item['shuffled_prompt_loss']:10.6f} | "
            f"{item['delta']:+10.6f}"
        )


# ==========================================
# Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--init",
        choices=[
            "pretrained",
            "scratch",
            "both"
        ],
        default="both"
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    parser.add_argument(
        "--generation",
        action="store_true"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.batch_size < 1:

        parser.error("Invalid batch size")

    if args.limit < 0:

        parser.error("Invalid limit")

    if args.top_k < 1:

        parser.error("Invalid top-k")

    if (
        not math.isfinite(args.temperature)
        or args.temperature <= 0
    ):

        parser.error("Invalid temperature")

    records = load_jsonl(
        DATA_DIR / f"{args.split}.jsonl"
    )

    train_records = load_jsonl(
        DATA_DIR / "train.jsonl"
    )

    if args.limit:

        rng = random.Random(args.seed)

        records = rng.sample(
            records,
            min(
                args.limit,
                len(records)
            )
        )

    if len(records) < 2:

        raise ValueError(
            "At least two records required"
        )

    initializations = (
        ["pretrained", "scratch"]
        if args.init == "both"
        else [args.init]
    )

    run_dir = OUTPUT_DIR / (
        f"{args.split}_{time.time_ns()}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    reports = {}

    reference_tokenizer_hash = None

    print("=" * 60)
    print("MEMEGPT V3 DIAGNOSTIC EVALUATION")
    print("=" * 60)

    print("Split:", args.split)
    print("Records:", len(records))
    print("Generation:", args.generation)

    for initialization in initializations:

        generator = MemeGeneratorV3(
            initialization=initialization
        )

        integrity = verify_checkpoint(
            initialization,
            generator
        )

        tokenizer_hash = integrity[
            "tokenizer_sha256"
        ]

        if reference_tokenizer_hash is None:

            reference_tokenizer_hash = (
                tokenizer_hash
            )

        elif (
            tokenizer_hash
            != reference_tokenizer_hash
        ):

            raise ValueError(
                "Model tokenizer mismatch"
            )

        offset_mode = detect_offset_mode(
            generator.tokenizer
        )

        (
            correct,
            shuffled,
            pairing_report
        ) = build_diagnostic_datasets(
            generator,
            records,
            args.seed,
            offset_mode
        )

        inspect_components(
            generator,
            correct[0]
        )

        print(
            "\nEvaluating correct prompts..."
        )

        correct_report = evaluate_components(
            generator,
            correct,
            args.batch_size
        )

        print(
            "Evaluating shuffled prompts..."
        )

        shuffled_report = evaluate_components(
            generator,
            shuffled,
            args.batch_size
        )

        # Full validation must reproduce
        # the original checkpoint loss.

        if (
            args.split == "val"
            and args.limit == 0
        ):

            actual = correct_report[
                "overall"
            ]["loss"]

            expected = integrity[
                "validation_loss"
            ]

            difference = abs(
                actual - expected
            )

            print(
                "\nCheckpoint loss difference:",
                difference
            )

            if difference > 1e-4:

                raise RuntimeError(
                    "Validation loss mismatch"
                )

            print(
                "Checkpoint loss reproduction: PASS"
            )

        sensitivity = compare_prompt_losses(
            correct_report,
            shuffled_report
        )

        report = {
            "initialization":
                initialization,

            "checkpoint_epoch":
                generator.epoch,

            "integrity": integrity,

            "split": args.split,

            "records": len(records),

            "offset_mode": offset_mode,

            "prompt_pairing":
                pairing_report,

            "correct_prompt":
                correct_report,

            "shuffled_prompt":
                shuffled_report,

            "prompt_sensitivity":
                sensitivity
        }

        print_component_report(
            correct_report
        )

        print_sensitivity_report(
            sensitivity
        )

        if args.generation:

            print(
                "\nEvaluating generation..."
            )

            report["generation"] = (
                evaluate_generation(
                    generator,
                    records,
                    train_records,
                    args.temperature,
                    args.top_k,
                    args.seed,
                    run_dir
                    / f"{initialization}_samples.jsonl"
                )
            )

            print("\nGENERATION METRICS")

            print(json.dumps(
                report["generation"],
                ensure_ascii=False,
                indent=2
            ))

        reports[initialization] = report

        atomic_json(
            report,
            run_dir
            / f"{initialization}_report.json"
        )

        del generator
        del correct
        del shuffled

        if torch.backends.mps.is_available():

            torch.mps.empty_cache()

    combined = {
        "settings": vars(args),

        "evaluation_dataset_sha256":
            sha256_file(
                DATA_DIR
                / f"{args.split}.jsonl"
            ),

        "reports": reports
    }

    atomic_json(
        combined,
        run_dir / "comparison.json"
    )

    print("\n" + "=" * 60)
    print("DIAGNOSTIC EVALUATION COMPLETED")
    print("=" * 60)

    print("\nMODEL COMPARISON")

    for name, report in reports.items():

        overall = report[
            "correct_prompt"
        ]["overall"]

        caption = report[
            "correct_prompt"
        ]["caption"]

        sensitivity = report[
            "prompt_sensitivity"
        ]["caption"]

        print(f"\n{name.upper()}")

        print(
            "Overall loss:",
            overall["loss"]
        )

        print(
            "Caption loss:",
            caption["loss"]
        )

        print(
            "Caption accuracy:",
            caption["accuracy_percent"]
        )

        print(
            "Caption sensitivity:",
            sensitivity["delta"]
            if sensitivity is not None
            else None
        )

        if "generation" in report:

            print(
                "Format accuracy:",
                report["generation"][
                    "format_accuracy_percent"
                ]
            )

    print("\nOutput directory:", run_dir)

    print(
        "Comparison report:",
        run_dir / "comparison.json"
    )


if __name__ == "__main__":
    main()

