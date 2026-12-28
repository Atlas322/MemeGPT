
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()

        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.value = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        weights = q @ k.transpose(-2, -1)

        weights = weights * k.shape[-1] ** -0.5

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)

        output = weights @ v

        return output


if __name__ == "__main__":

    torch.manual_seed(42)

    x = torch.randn(2, 8, 32)

    head = Head(
        n_embd=32,
        head_size=16,
        block_size=8
    )

    output = head(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print(
        "Parameters:",
        sum(p.numel() for p in head.parameters())
    )

