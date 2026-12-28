
import torch
import torch.nn as nn

from multi_head import MultiHeadAttention
from feed_forward import FeedForward


class Block(nn.Module):

    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()

        self.sa = MultiHeadAttention(
            n_embd,
            num_heads,
            block_size
        )

        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.sa(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))

        return x


if __name__ == "__main__":

    torch.manual_seed(42)

    x = torch.randn(2, 8, 32)

    block = Block(
        n_embd=32,
        num_heads=4,
        block_size=8
    )

    output = block(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print(
        "Parameters:",
        sum(p.numel() for p in block.parameters())
    )

