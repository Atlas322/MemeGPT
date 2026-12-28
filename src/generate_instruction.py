
import argparse
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import sentencepiece as spm

from gpt import MemeGPT


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT / "checkpoints/memegpt_v2_small_best.pt"
)

REGISTRY_PATH = ROOT / "templates/registry.json"


class MemeGenerator:

    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        device=None
    ):

        self.device = device or (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.config = checkpoint["config"]

        self.tokenizer = (
            spm.SentencePieceProcessor(
                model_proto=checkpoint[
                    "tokenizer_proto"
                ]
            )
        )

        self.eos_id = self.tokenizer.piece_to_id(
            "<EOS>"
        )

        self.pad_id = self.tokenizer.pad_id()
        self.unk_id = self.tokenizer.unk_id()

        self.model = MemeGPT(
            **self.config
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.registry = self._load_registry()

        print("Device:", self.device)

        print(
            "Model parameters:",
            f"{sum(p.numel() for p in self.model.parameters()):,}"
        )

        print(
            "Vocabulary:",
            self.tokenizer.get_piece_size()
        )

        print("Checkpoint epoch:", checkpoint["epoch"])

        print(
            "Validation loss:",
            checkpoint["val_loss"]
        )

        print("Model loaded successfully.")

    def _load_registry(self):

        with REGISTRY_PATH.open(
            encoding="utf-8"
        ) as f:

            registry = json.load(f)

        return {
            str(item["template_id"]): item
            for item in registry
        }

    def build_prompt(self, instruction):

        instruction = instruction.strip()

        if not instruction:

            raise ValueError(
                "Instruction cannot be empty"
            )

        if "\n" in instruction:

            raise ValueError(
                "Instruction must be a single line"
            )

        if re.search(r"<[^>]+>", instruction):

            raise ValueError(
                "Instruction contains reserved markers"
            )

        return (
            f"<BOS>\n"
            f"<INSTRUCTION> {instruction}\n"
        )

    @torch.inference_mode()
    def generate(
        self,
        instruction,
        max_new_tokens=120,
        temperature=0.7,
        top_k=20
    ):

        if temperature <= 0:

            raise ValueError(
                "Temperature must be positive"
            )

        if top_k is not None and top_k < 1:

            raise ValueError(
                "Top-k must be positive"
            )

        if max_new_tokens < 1:

            raise ValueError(
                "max_new_tokens must be positive"
            )

        prompt = self.build_prompt(
            instruction
        )

        prompt_ids = self.tokenizer.encode(
            prompt,
            out_type=int
        )

        prompt_length = len(prompt_ids)

        block_size = self.config["block_size"]

        available_tokens = (
            block_size - prompt_length
        )

        if available_tokens < 1:

            raise ValueError(
                "Instruction is too long"
            )

        max_new_tokens = min(
            max_new_tokens,
            available_tokens
        )

        idx = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device
        )

        generated_ids = []

        stopped_by_eos = False

        if self.device == "mps":

            torch.mps.synchronize()

        start_time = time.perf_counter()

        for _ in range(max_new_tokens):

            logits, _ = self.model(idx)

            logits = logits[:, -1, :]

            logits = logits / temperature

            # Prevent invalid special tokens.

            blocked_ids = [
                self.pad_id,
                self.unk_id,
                self.tokenizer.piece_to_id(
                    "<BOS>"
                ),
                self.tokenizer.piece_to_id(
                    "<INSTRUCTION>"
                )
            ]

            for token_id in blocked_ids:

                if token_id >= 0:

                    logits[:, token_id] = (
                        float("-inf")
                    )

            # Top-k sampling.

            if top_k is not None:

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

            # Stop immediately at EOS.

            if token_id == self.eos_id:

                stopped_by_eos = True

                break

        if self.device == "mps":

            torch.mps.synchronize()

        elapsed = time.perf_counter() - start_time

        full_text = self.tokenizer.decode(
            prompt_ids + generated_ids
        )

        if not full_text.startswith(prompt):

            raise RuntimeError(
                "Decoded prompt boundary mismatch"
            )

        completion = full_text[len(prompt):]

        result = self.parse_completion(
            completion
        )

        result["instruction"] = instruction

        result["raw_completion"] = completion

        result["generation"] = {
            "prompt_tokens": prompt_length,
            "generated_tokens": len(generated_ids),
            "stopped_by_eos": stopped_by_eos,
            "seconds": round(elapsed, 4),
            "tokens_per_second": round(
                len(generated_ids)
                / max(elapsed, 1e-8),
                2
            ),
            "temperature": temperature,
            "top_k": top_k
        }

        if not stopped_by_eos:

            result["errors"].append(
                "Missing EOS"
            )

            result["valid"] = False

        return result

    def parse_completion(self, text):

        errors = []

        topic = None
        style = None
        template_id = None

        captions = {}

        body = text.split("<EOS>", 1)[0]

        expected_order = [
            "<TOPIC>",
            "<STYLE>",
            "<TEMPLATE>"
        ]

        observed_order = []

        for line in body.splitlines():

            line = line.strip()

            if not line:

                continue

            if line.startswith("<TOPIC>"):

                if topic is not None:

                    errors.append("Duplicate topic")

                topic = line[
                    len("<TOPIC>"):
                ].strip()

                observed_order.append("<TOPIC>")

            elif line.startswith("<STYLE>"):

                if style is not None:

                    errors.append("Duplicate style")

                style = line[
                    len("<STYLE>"):
                ].strip()

                observed_order.append("<STYLE>")

            elif line.startswith("<TEMPLATE>"):

                if template_id is not None:

                    errors.append("Duplicate template")

                template_id = line[
                    len("<TEMPLATE>"):
                ].strip()

                observed_order.append("<TEMPLATE>")

            else:

                match = re.fullmatch(
                    r"<CAPTION_(\d+)>\s*(.*)",
                    line
                )

                if match:

                    number = int(match.group(1))

                    if number in captions:

                        errors.append(
                            f"Duplicate caption {number}"
                        )

                    captions[number] = (
                        match.group(2)
                    )

                    observed_order.append(
                        f"<CAPTION_{number}>"
                    )

                else:

                    errors.append(
                        f"Unexpected line: {line}"
                    )

        if not topic:

            errors.append("Missing topic")

        if not style:

            errors.append("Missing style")

        template = self.registry.get(
            template_id
        )

        if template is None:

            errors.append(
                f"Unknown template: {template_id}"
            )

        else:

            expected_count = template[
                "caption_count"
            ]

            expected_numbers = list(
                range(1, expected_count + 1)
            )

            if sorted(captions) != expected_numbers:

                errors.append(
                    "Caption count or numbering mismatch"
                )

            expected_order.extend([
                f"<CAPTION_{i}>"
                for i in expected_numbers
            ])

            if observed_order != expected_order:

                errors.append(
                    "Incorrect field order"
                )

        caption_list = [
            captions[i]
            for i in sorted(captions)
        ]

        if not any(
            caption.strip()
            for caption in caption_list
        ):

            errors.append(
                "All captions are empty"
            )

        renderer_ready = False

        if template:

            local_path = template.get(
                "local_path"
            )

            renderer_ready = bool(
                local_path
                and (ROOT / local_path).is_file()
                and template.get("annotated")
                and len(
                    template.get(
                        "text_regions", []
                    )
                ) == template["caption_count"]
            )

        return {
            "valid": len(errors) == 0,
            "topic": topic,
            "style": style,
            "template_id": template_id,
            "template_name": (
                template["name"]
                if template
                else None
            ),
            "captions": caption_list,
            "renderer_ready": renderer_ready,
            "errors": errors
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        type=str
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
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT)
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.seed is not None:

        torch.manual_seed(args.seed)

    generator = MemeGenerator(
        checkpoint_path=args.checkpoint
    )

    def run(instruction):

        result = generator.generate(
            instruction=instruction,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k
        )

        print("\n" + "=" * 60)

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2
            )
        )

        print("=" * 60)

    if args.prompt:

        run(args.prompt)

        return

    print("\nMemeGPT v2 Interactive Mode")
    print("Type exit to quit.")

    while True:

        try:

            instruction = input(
                "\nТа: "
            ).strip()

            if instruction.lower() in (
                "exit",
                "quit"
            ):

                break

            if not instruction:

                continue

            run(instruction)

        except KeyboardInterrupt:

            print("\nGoodbye!")

            break

        except EOFError:

            break

        except ValueError as error:

            print("Error:", error)


if __name__ == "__main__":

    main()

