
import sentencepiece as spm


class BPETokenizer:

    def __init__(
        self,
        model_path="tokenizers/meme_bpe.model"
    ):

        self.sp = spm.SentencePieceProcessor(
            model_file=model_path
        )

        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text):

        return self.sp.encode(
            text,
            out_type=int
        )

    def decode(self, tokens):

        return self.sp.decode(tokens)

    def tokenize(self, text):

        return self.sp.encode(
            text,
            out_type=str
        )


if __name__ == "__main__":

    tokenizer = BPETokenizer()

    text = "Цалин буусан өдөр"

    encoded = tokenizer.encode(text)

    print("Vocabulary:", tokenizer.vocab_size)
    print("Text:", text)
    print("Tokens:", tokenizer.tokenize(text))
    print("Encoded:", encoded)
    print("Decoded:", tokenizer.decode(encoded))

