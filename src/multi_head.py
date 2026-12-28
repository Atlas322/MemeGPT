import torch
import torch.nn as nn

from attention import Head


class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()

        assert n_embd % num_heads == 0

        head_size = n_embd // num_heads

        self.heads = nn.ModuleList([
            Head(
                n_embd,
                head_size,
                block_size
            )
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(n_embd, n_embd)

        self.dropout = nn.Dropout(0.2)

    def forward(self, x):

        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        out = self.proj(out)

        out = self.dropout(out)

        return out
