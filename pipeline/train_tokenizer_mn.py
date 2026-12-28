"""Train a SentencePiece BPE tokenizer for the instruction-conditioned Mongolian dataset.

Writes tokenizers/memegpt_mn_bpe.model (the legacy tokenizers/meme_bpe.model is untouched).
Structural markers and template ids are user_defined_symbols, so each one is a single
token that is never split or merged with neighbouring text.

Usage:
    .venv/bin/python pipeline/train_tokenizer_mn.py [--vocab 4000]
"""

import json
import sys
from collections import Counter
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
PREFIX = ROOT / "tokenizers/memegpt_mn_bpe"
MAX_CAPTIONS = 5

MARKERS = ["<BOS>", "<EOS>", "<INSTRUCTION>", "<TOPIC>", "<STYLE>", "<TEMPLATE>"] + [
    f"<CAPTION_{i}>" for i in range(1, MAX_CAPTIONS + 1)
]


def main():
    vocab = int(sys.argv[sys.argv.index("--vocab") + 1]) if "--vocab" in sys.argv else 4000
    train = ROOT / "data/train.txt"
    template_ids = sorted({
        json.loads(l)["template_id"]
        for l in (ROOT / "data/processed/train.jsonl").open(encoding="utf-8")
    })
    # "\n" is a symbol too so the line structure survives encode/decode.
    symbols = MARKERS + template_ids + ["\n"]

    spm.SentencePieceTrainer.train(
        input=str(train),
        model_prefix=str(PREFIX),
        model_type="bpe",
        vocab_size=vocab,
        character_coverage=1.0,
        byte_fallback=True,
        unk_id=0, bos_id=-1, eos_id=-1, pad_id=1,
        user_defined_symbols=symbols,
        split_digits=False,
        normalization_rule_name="identity",  # data is NFC-cleaned; keep ², ™ etc. exactly
        remove_extra_whitespaces=False,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_file=str(PREFIX) + ".model")

    # 1) every marker / template id is exactly one piece
    bad = [s for s in symbols if sp.encode(s, out_type=str) not in ([s], ["▁", s])]
    # 2) round trip + length stats on all splits
    stats = {}
    for split in ("train", "val", "test"):
        lens, unk, mismatch = [], 0, 0
        for line in (ROOT / f"data/processed/{split}.jsonl").open(encoding="utf-8"):
            ex = json.loads(line)
            ids = sp.encode(ex["text"])
            lens.append(len(ids))
            unk += ids.count(sp.unk_id())
            mismatch += sp.decode(ids) != ex["text"]
            prompt_len = len(sp.encode(ex["prompt"]))
            assert prompt_len < len(ids)
        lens.sort()
        stats[split] = {
            "examples": len(lens), "tokens_mean": round(sum(lens) / len(lens), 1),
            "tokens_p95": lens[int(0.95 * (len(lens) - 1))], "tokens_max": lens[-1],
            "examples_over_128": sum(l > 128 for l in lens), "unk_tokens": unk,
            "roundtrip_mismatches": mismatch,
        }
    sample = (ROOT / "data/val.txt").read_text(encoding="utf-8").split("\n\n")[0]
    legacy = spm.SentencePieceProcessor(model_file=str(ROOT / "tokenizers/meme_bpe.model"))
    out = {
        "model": str(PREFIX.relative_to(ROOT)) + ".model",
        "vocab_size": sp.get_piece_size(),
        "user_defined_symbols": len(symbols),
        "markers_not_single_token": bad,
        "split_stats": stats,
        "sample_pieces": sp.encode(sample, out_type=str)[:40],
        "legacy_tokenizer_marker_pieces": {m: legacy.encode(m, out_type=str) for m in MARKERS[2:5]},
    }
    (ROOT / "tokenizers/memegpt_mn_bpe_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("vocab_size", "markers_not_single_token", "split_stats")},
                     ensure_ascii=False, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
