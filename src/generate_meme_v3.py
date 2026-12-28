
import argparse
import json
import re
import time
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import sentencepiece as spm

from gpt_v3 import GPT, GPTConfig


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS = {
    "pretrained": (
        ROOT / "checkpoints/v3"
        / "memegpt_v3_sft_pretrained/best.pt"
    ),
    "scratch": (
        ROOT / "checkpoints/v3"
        / "memegpt_v3_sft_scratch/best.pt"
    )
}

REGISTRY_PATH = ROOT / "templates/registry.json"

TRAIN_PATH = ROOT / "data/processed/train.jsonl"


class MemeGeneratorV3:

    def __init__(
        self,
        initialization="pretrained",
        checkpoint_path=None,
        device=None
    ):

        self.device = device or (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        checkpoint_path = (
            checkpoint_path
            or CHECKPOINTS[initialization]
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.config = GPTConfig(
            **checkpoint["config"]
        )

        self.initialization = checkpoint[
            "initialization"
        ]

        self.epoch = checkpoint["epoch"]

        self.tokenizer = (
            spm.SentencePieceProcessor(
                model_proto=checkpoint[
                    "tokenizer_proto"
                ]
            )
        )

        if (
            self.tokenizer.get_piece_size()
            != self.config.vocab_size
        ):
            raise ValueError(
                "Tokenizer vocabulary mismatch"
            )

        self.model = GPT(
            self.config
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.eos_id = self.get_symbol_id(
            "<EOS>"
        )

        self.blocked_ids = sorted({
            self.tokenizer.pad_id(),
            self.tokenizer.unk_id(),
            self.get_symbol_id("<BOS>"),
            self.get_symbol_id("<INSTRUCTION>"),
            self.get_symbol_id("<|endoftext|>")
        } - {-1})

        # Load template registry.

        with REGISTRY_PATH.open(
            encoding="utf-8"
        ) as f:

            registry = json.load(f)

        self.templates = {
            str(item["template_id"]): item
            for item in registry
        }

        # Only labels and templates present
        # in training data are considered known.

        self.allowed_topics = set()
        self.allowed_styles = set()
        self.allowed_templates = set()

        with TRAIN_PATH.open(
            encoding="utf-8"
        ) as f:

            for line in f:

                if not line.strip():
                    continue

                item = json.loads(line)

                self.allowed_topics.add(
                    item["topic"]
                )

                self.allowed_styles.add(
                    item["style"]
                )

                self.allowed_templates.add(
                    str(item["template_id"])
                )

        print("=" * 60)
        print("MEMEGPT V3 INFERENCE")
        print("=" * 60)

        print("Device:", self.device)
        print("Initialization:", self.initialization)
        print("Checkpoint epoch:", self.epoch)

        print(
            "Parameters:",
            f"{self.model.count_parameters():,}"
        )

        print(
            "Validation loss:",
            checkpoint["val_loss"]
        )

        print(
            "Known templates:",
            len(self.allowed_templates)
        )

    def get_symbol_id(self, symbol):

        token_id = self.tokenizer.piece_to_id(
            symbol
        )

        if (
            self.tokenizer.id_to_piece(token_id)
            != symbol
        ):
            raise ValueError(
                f"Missing special symbol: {symbol}"
            )

        return token_id

    def synchronize(self):

        if self.device == "mps":
            torch.mps.synchronize()

    def build_prompt(self, instruction):

        instruction = instruction.strip()

        if not instruction:
            raise ValueError("Empty instruction")

        if "\n" in instruction or "\r" in instruction:
            raise ValueError(
                "Instruction must be one line"
            )

        if re.search(r"<[^>]+>", instruction):
            raise ValueError(
                "Instruction contains reserved markers"
            )

        return (
            "<BOS>\n"
            f"<INSTRUCTION> {instruction}\n"
        )

    # ======================================
    # Structured output parser
    # ======================================

    def parse_completion(
        self,
        completion,
        stopped_by_eos
    ):

        errors = []

        if not stopped_by_eos:
            errors.append("missing_eos")

        lines = [
            line.strip()
            for line in completion.splitlines()
            if line.strip()
        ]

        if not lines or lines[-1] != "<EOS>":

            errors.append("invalid_eos_position")

        else:

            lines = lines[:-1]

        fields = {}
        captions = {}

        field_order = []

        for line in lines:

            match = re.fullmatch(
                r"<(TOPIC|STYLE|TEMPLATE)>\s+(.+)",
                line
            )

            if match:

                name, value = match.groups()

                if name in fields:
                    errors.append(
                        f"duplicate_{name.lower()}"
                    )

                if re.search(r"<[^>]+>", value):
                    errors.append(
                        f"invalid_{name.lower()}_value"
                    )

                fields[name] = value.strip()

                field_order.append(name)

                continue

            match = re.fullmatch(
                r"<CAPTION_(\d+)>\s+(.+)",
                line
            )

            if match:

                number = int(match.group(1))
                caption = match.group(2).strip()

                if number in captions:
                    errors.append(
                        f"duplicate_caption_{number}"
                    )

                if re.search(r"<[^>]+>", caption):
                    errors.append(
                        f"invalid_caption_{number}"
                    )

                if not caption:
                    errors.append(
                        f"empty_caption_{number}"
                    )

                captions[number] = caption

                field_order.append(
                    f"CAPTION_{number}"
                )

                continue

            errors.append(
                f"unexpected_line: {line}"
            )

        topic = fields.get("TOPIC")
        style = fields.get("STYLE")
        template_id = fields.get("TEMPLATE")

        if topic not in self.allowed_topics:
            errors.append("unknown_topic")

        if style not in self.allowed_styles:
            errors.append("unknown_style")

        if template_id not in self.allowed_templates:
            errors.append("unknown_training_template")

        template = self.templates.get(
            template_id
        )

        caption_numbers = sorted(captions)

        expected_numbers = list(
            range(1, len(captions) + 1)
        )

        if caption_numbers != expected_numbers:
            errors.append(
                "non_consecutive_caption_numbers"
            )

        if not captions:
            errors.append("missing_captions")

        expected_order = [
            "TOPIC",
            "STYLE",
            "TEMPLATE"
        ] + [
            f"CAPTION_{i}"
            for i in expected_numbers
        ]

        if field_order != expected_order:
            errors.append("invalid_field_order")

        caption_list = [
            captions[i]
            for i in caption_numbers
        ]

        renderer_ready = False
        template_name = None

        if template is None:

            errors.append("unknown_registry_template")

        else:

            template_name = template.get(
                "name",
                template.get("template_name")
            )

            expected_count = int(
                template["caption_count"]
            )

            if len(caption_list) != expected_count:

                errors.append(
                    "caption_count_mismatch"
                )

            local_path = template.get(
                "local_path"
            )

            regions = template.get(
                "text_regions",
                template.get("regions", [])
            )

            renderer_ready = bool(
                template.get("downloaded")
                and template.get("annotated")
                and local_path
                and (ROOT / local_path).is_file()
                and len(regions) == expected_count
                and len(caption_list) == expected_count
            )

        return {
            "valid": len(errors) == 0,

            "topic": topic,
            "style": style,

            "template_id": template_id,
            "template_name": template_name,

            "captions": caption_list,

            "renderer_ready": (
                renderer_ready
                and len(errors) == 0
            ),

            "errors": errors
        }

    # ======================================
    # Autoregressive generation
    # ======================================

    @torch.inference_mode()
    def generate(
        self,
        instruction,
        max_new_tokens=120,
        temperature=0.7,
        top_k=20
    ):

        if (
            not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError(
                "Invalid temperature"
            )

        if top_k < 1:
            raise ValueError("Invalid top_k")

        if max_new_tokens < 1:
            raise ValueError(
                "Invalid max_new_tokens"
            )

        prompt = self.build_prompt(
            instruction
        )

        prompt_ids = self.tokenizer.encode(
            prompt,
            out_type=int
        )

        if (
            self.tokenizer.decode(prompt_ids)
            != prompt
        ):
            raise ValueError(
                "Prompt round-trip mismatch"
            )

        available = (
            self.config.block_size
            - len(prompt_ids)
        )

        if available < 1:
            raise ValueError(
                "Prompt exceeds context limit"
            )

        max_new_tokens = min(
            max_new_tokens,
            available
        )

        idx = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device
        )

        generated_ids = []

        stopped_by_eos = False

        self.synchronize()

        start = time.perf_counter()

        for _ in range(max_new_tokens):

            logits, _ = self.model(idx)

            logits = (
                logits[:, -1, :].clone()
                / temperature
            )

            logits[:, self.blocked_ids] = (
                float("-inf")
            )

            k = min(
                top_k,
                logits.size(-1)
            )

            values, _ = torch.topk(
                logits,
                k
            )

            logits = logits.masked_fill(
                logits < values[:, [-1]],
                float("-inf")
            )

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            token_id = next_token.item()

            generated_ids.append(token_id)

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

            if token_id == self.eos_id:

                stopped_by_eos = True

                break

        self.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        full_text = self.tokenizer.decode(
            prompt_ids + generated_ids
        )

        if not full_text.startswith(prompt):

            raise RuntimeError(
                "Decoded prompt boundary mismatch"
            )

        completion = full_text[len(prompt):]

        result = self.parse_completion(
            completion,
            stopped_by_eos
        )

        result["instruction"] = instruction

        result["initialization"] = (
            self.initialization
        )

        result["checkpoint_epoch"] = self.epoch

        result["raw_completion"] = completion

        result["generation"] = {
            "prompt_tokens": len(prompt_ids),

            "generated_tokens":
                len(generated_ids),

            "stopped_by_eos":
                stopped_by_eos,

            "temperature": temperature,

            "top_k": top_k,

            "seconds": round(elapsed, 4),

            "tokens_per_second": round(
                len(generated_ids)
                / max(elapsed, 1e-8),
                2
            )
        }

        return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--init",
        choices=["pretrained", "scratch"],
        default="pretrained"
    )

    parser.add_argument(
        "--checkpoint",
        default=None
    )

    parser.add_argument(
        "--prompt",
        default=None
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
        "--max-new-tokens",
        type=int,
        default=120
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default=None
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    generator = MemeGeneratorV3(
        initialization=args.init,
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    def run(prompt):

        result = generator.generate(
            instruction=prompt,

            max_new_tokens=
                args.max_new_tokens,

            temperature=args.temperature,

            top_k=args.top_k
        )

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ))

    if args.prompt:

        run(args.prompt)
        return

    print("\nInteractive MemeGPT v3")
    print("Type exit to quit.")

    while True:

        try:

            prompt = input("\nInstruction: ")

            if prompt.strip().lower() in (
                "exit", "quit"
            ):
                break

            if prompt.strip():
                run(prompt)

        except (KeyboardInterrupt, EOFError):

            print("\nGoodbye!")
            break

        except ValueError as error:

            print("Error:", error)


if __name__ == "__main__":
    main()

