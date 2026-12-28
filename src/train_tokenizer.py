
from pathlib import Path

import sentencepiece as spm


Path("tokenizers").mkdir(exist_ok=True)


spm.SentencePieceTrainer.train(
    input="data/train.txt",
    model_prefix="tokenizers/meme_bpe",

    model_type="bpe",
    vocab_size=1024,

    character_coverage=1.0,

    unk_id=0,
    bos_id=1,
    eos_id=2,
    pad_id=3,

    user_defined_symbols=[
        "<BOS>",
        "<EOS>"
    ],

    hard_vocab_limit=False
)


sp = spm.SentencePieceProcessor(
    model_file="tokenizers/meme_bpe.model"
)


samples = [
    "Монгол программист",
    "Цалин буусан өдөр",
    "Нэг bug засах гэсэн би",
    "Git history миний намтар болжээ"
]


print("\nVocabulary:", sp.get_piece_size())


for text in samples:

    tokens = sp.encode(text, out_type=str)
    ids = sp.encode(text, out_type=int)

    print("\nText:", text)
    print("Characters:", len(text))
    print("Tokens:", tokens)
    print("Token IDs:", ids)
    print("Token count:", len(ids))
    print("Decoded:", sp.decode(ids))

