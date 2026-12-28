
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import sentencepiece as spm

from gpt_v3 import GPT, GPTConfig


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT
    / "checkpoints/v3"
    / "memegpt_v3_base_small"
    / "best.pt"
)


class BaseGenerator:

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

        self.config = GPTConfig(
            **checkpoint["config"]
        )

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

        self.eot_id = self.tokenizer.piece_to_id(
            "<|endoftext|>"
        )

        if self.tokenizer.id_to_piece(
            self.eot_id
        ) != "<|endoftext|>":

            raise ValueError("Missing EOT token")

        self.model = GPT(
            self.config
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.checkpoint = checkpoint

        # Exclude tokens that do not belong
        # in ordinary language completion.

        markers = [
            "<BOS>",
            "<EOS>",
            "<INSTRUCTION>",
            "<TOPIC>",
            "<STYLE>",
            "<TEMPLATE>"
        ]

        markers += [
            f"<CAPTION_{i}>"
            for i in range(1, 6)
        ]

        self.blocked_ids = {
            self.tokenizer.unk_id(),
            self.tokenizer.pad_id()
        }

        for marker in markers:

            token_id = (
                self.tokenizer.piece_to_id(
                    marker
                )
            )

            if (
                self.tokenizer.id_to_piece(token_id)
                == marker
            ):

                self.blocked_ids.add(token_id)

        self.blocked_ids = sorted(
            token_id
            for token_id in self.blocked_ids
            if token_id >= 0
        )

        print("=" * 60)
        print("MONGOLIAN BASE MODEL")
        print("=" * 60)

        print("Device:", self.device)

        print(
            "Parameters:",
            f"{self.model.count_parameters():,}"
        )

        print(
            "Vocabulary:",
            self.config.vocab_size
        )

        print(
            "Context:",
            self.config.block_size
        )

        print(
            "Checkpoint epoch:",
            checkpoint["epoch"]
        )

        print(
            "Validation loss:",
            checkpoint["val_loss"]
        )

        print("EOT ID:", self.eot_id)
        print("Model loaded successfully.")

    def synchronize(self):

        if self.device == "mps":

            torch.mps.synchronize()

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_k=40,
        repetition_penalty=1.0
    ):

        if not prompt.strip():

            raise ValueError("Empty prompt")

        if temperature <= 0:

            raise ValueError(
                "Temperature must be positive"
            )

        if top_k < 1:

            raise ValueError(
                "Top-k must be positive"
            )

        if max_new_tokens < 1:

            raise ValueError(
                "max_new_tokens must be positive"
            )

        if repetition_penalty < 1.0:

            raise ValueError(
                "Repetition penalty must be >= 1"
            )

        prompt_ids = self.tokenizer.encode(
            prompt,
            out_type=int
        )

        if self.tokenizer.decode(
            prompt_ids
        ) != prompt:

            raise ValueError(
                "Prompt round-trip mismatch"
            )

        if len(prompt_ids) >= (
            self.config.block_size
        ):

            raise ValueError("Prompt too long")

        if self.eot_id in prompt_ids:

            raise ValueError(
                "Prompt contains EOT"
            )

        idx = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device
        )

        generated_ids = []

        stopped_by_eot = False

        self.synchronize()

        start = time.perf_counter()

        for _ in range(max_new_tokens):

            context = idx[
                :, -self.config.block_size:
            ]

            logits, _ = self.model(context)

            logits = logits[:, -1, :].clone()

            # Optional repetition penalty.

            if (
                repetition_penalty > 1.0
                and generated_ids
            ):

                seen = torch.tensor(
                    sorted(set(generated_ids[-64:])),
                    dtype=torch.long,
                    device=self.device
                )

                scores = logits[:, seen]

                scores = torch.where(
                    scores < 0,
                    scores * repetition_penalty,
                    scores / repetition_penalty
                )

                logits[:, seen] = scores

            # Block invalid structural tokens.

            logits[:, self.blocked_ids] = (
                float("-inf")
            )

            logits = logits / temperature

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

            if token_id == self.eot_id:

                stopped_by_eot = True

                break

        self.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        # Exclude document boundary from
        # the displayed text.

        display_ids = generated_ids

        if stopped_by_eot:

            display_ids = generated_ids[:-1]

        full_text = self.tokenizer.decode(
            prompt_ids + display_ids
        )

        if not full_text.startswith(prompt):

            raise RuntimeError(
                "Decoded prompt boundary mismatch"
            )

        completion = full_text[len(prompt):]

        return {
            "prompt": prompt,
            "completion": completion,
            "full_text": full_text,

            "prompt_tokens": len(prompt_ids),

            "generated_tokens":
                len(generated_ids),

            "stopped_by_eot": stopped_by_eot,

            "seconds": round(elapsed, 4),

            "tokens_per_second": round(
                len(generated_ids)
                / max(elapsed, 1e-8),
                2
            ),

            "temperature": temperature,
            "top_k": top_k,

            "repetition_penalty":
                repetition_penalty
        }

    @torch.inference_mode()
    def predict_next(self, prompt, top_n=10):

        if not prompt.strip():

            raise ValueError("Empty prompt")

        ids = self.tokenizer.encode(
            prompt,
            out_type=int
        )

        idx = torch.tensor(
            [ids[-self.config.block_size:]],
            dtype=torch.long,
            device=self.device
        )

        logits, _ = self.model(idx)

        # Raw model probabilities.
        # No temperature or top-k filtering.

        probabilities = F.softmax(
            logits[0, -1],
            dim=-1
        )

        values, indices = torch.topk(
            probabilities,
            min(top_n, self.config.vocab_size)
        )

        predictions = []

        for probability, token_id in zip(
            values.tolist(),
            indices.tolist()
        ):

            predictions.append({
                "token_id": token_id,

                "piece":
                    self.tokenizer.id_to_piece(
                        token_id
                    ),

                "probability": round(
                    probability, 6
                )
            })

        return predictions


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        type=str
    )

    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT)
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default=None
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=40
    )

    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--predict-next",
        action="store_true"
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    generator = BaseGenerator(
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    def run(prompt):

        if args.predict_next:

            result = generator.predict_next(
                prompt
            )

        else:

            result = generator.generate(
                prompt=prompt,

                max_new_tokens=
                    args.max_new_tokens,

                temperature=args.temperature,

                top_k=args.top_k,

                repetition_penalty=
                    args.repetition_penalty
            )

        print("\n" + "=" * 60)

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ))

        print("=" * 60)

    if args.prompt:

        run(args.prompt)

        return

    print("\nInteractive text completion")
    print("Type exit to quit.")

    while True:

        try:

            prompt = input("\nPrompt: ")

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

