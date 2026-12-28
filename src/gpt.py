
import torch
import torch.nn as nn
import torch.nn.functional as F

from block import Block


class MemeGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        n_embd=128,
        num_heads=4,
        n_layer=4,
        block_size=128
    ):
        super().__init__()

        self.block_size = block_size

        # Token embedding
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        # Position embedding
        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        # Transformer blocks
        self.blocks = nn.Sequential(*[
            Block(
                n_embd,
                num_heads,
                block_size
            )
            for _ in range(n_layer)
        ])

        # Final layer normalization
        self.ln_f = nn.LayerNorm(n_embd)

        # Language model head
        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        assert T <= self.block_size

        # Token embedding
        tok_emb = self.token_embedding_table(idx)

        # Position embedding
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        # Combine embeddings
        x = tok_emb + pos_emb

        # Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.ln_f(x)

        # Predict next token
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=0.7,
        top_k=10
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive"
            )

        if top_k is not None and top_k < 1:
            raise ValueError(
                "Top-K must be at least 1"
            )

        for _ in range(max_new_tokens):

            # Limit context length
            idx_cond = idx[:, -self.block_size:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Last token logits
            logits = logits[:, -1, :]

            # Apply temperature
            logits = logits / temperature

            # Top-K sampling
            if top_k is not None:

                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(logits, k)

                logits = logits.masked_fill(
                    logits < values[:, [-1]],
                    float("-inf")
                )

            # Convert logits to probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample next token
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Append generated token
            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx


if __name__ == "__main__":

    torch.manual_seed(42)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    vocab_size = 97

    model = MemeGPT(
        vocab_size=vocab_size
    ).to(device)

    x = torch.randint(
        0,
        vocab_size,
        (2, 32),
        device=device
    )

    y = torch.randint(
        0,
        vocab_size,
        (2, 32),
        device=device
    )

    logits, loss = model(x, y)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    model.eval()

    generated = model.generate(
        x[:, :1],
        max_new_tokens=10,
        temperature=0.5,
        top_k=5
    )

    print("Generated shape:", generated.shape)

