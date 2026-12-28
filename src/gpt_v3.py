
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:

    vocab_size: int = 8192
    block_size: int = 256

    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4

    dropout: float = 0.1
    bias: bool = True
    tie_weights: bool = True

    def __post_init__(self):

        if min(
            self.vocab_size,
            self.block_size,
            self.n_embd,
            self.n_head,
            self.n_layer
        ) < 1:

            raise ValueError(
                "Model dimensions must be positive"
            )

        if self.n_embd % self.n_head != 0:

            raise ValueError(
                "n_embd must be divisible by n_head"
            )

        if not 0 <= self.dropout < 1:

            raise ValueError("Invalid dropout")


# ==========================================
# Causal Self-Attention
# ==========================================

class CausalSelfAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        self.head_dim = (
            config.n_embd // config.n_head
        )

        self.dropout = config.dropout

        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
            bias=config.bias
        )

        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd,
            bias=config.bias
        )

        self.residual_dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x):

        B, T, C = x.shape

        # [B, T, 3C]

        qkv = self.qkv(x)

        # Split into Query, Key, Value.

        q, k, v = qkv.split(
            self.n_embd,
            dim=-1
        )

        # [B, T, C]
        # -> [B, T, H, D]
        # -> [B, H, T, D]

        q = q.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        # Causal attention prevents the model
        # from seeing future tokens.

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(
                self.dropout
                if self.training
                else 0.0
            ),
            is_causal=True
        )

        # Merge attention heads.

        y = y.transpose(1, 2)

        y = y.contiguous().view(
            B, T, C
        )

        y = self.proj(y)

        return self.residual_dropout(y)


# ==========================================
# Feed Forward Network
# ==========================================

class MLP(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.fc = nn.Linear(
            config.n_embd,
            4 * config.n_embd,
            bias=config.bias
        )

        self.activation = nn.GELU(
            approximate="tanh"
        )

        self.proj = nn.Linear(
            4 * config.n_embd,
            config.n_embd,
            bias=config.bias
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x):

        x = self.fc(x)
        x = self.activation(x)
        x = self.proj(x)

        return self.dropout(x)


# ==========================================
# Transformer Block
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.ln1 = nn.LayerNorm(
            config.n_embd,
            bias=config.bias
        )

        self.attn = CausalSelfAttention(
            config
        )

        self.ln2 = nn.LayerNorm(
            config.n_embd,
            bias=config.bias
        )

        self.mlp = MLP(config)

    def forward(self, x):

        x = x + self.attn(
            self.ln1(x)
        )

        x = x + self.mlp(
            self.ln2(x)
        )

        return x


# ==========================================
# GPT Model
# ==========================================

class GPT(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        self.block_size = config.block_size

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

        self.position_embedding = nn.Embedding(
            config.block_size,
            config.n_embd
        )

        self.embedding_dropout = nn.Dropout(
            config.dropout
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layer)
        ])

        self.ln_f = nn.LayerNorm(
            config.n_embd,
            bias=config.bias
        )

        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False
        )

        # Initialize parameters before tying.

        self.apply(self._init_weights)

        # Weight tying.

        if config.tie_weights:

            self.lm_head.weight = (
                self.token_embedding.weight
            )

        # Residual-scaled initialization.

        for name, parameter in (
            self.named_parameters()
        ):

            if name.endswith("proj.weight"):

                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=(
                        0.02 / math.sqrt(
                            2 * config.n_layer
                        )
                    )
                )

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:

                nn.init.zeros_(
                    module.bias
                )

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > self.block_size:

            raise ValueError(
                f"Sequence length {T} exceeds "
                f"context {self.block_size}"
            )

        positions = torch.arange(
            T,
            dtype=torch.long,
            device=idx.device
        )

        token_embeddings = (
            self.token_embedding(idx)
        )

        position_embeddings = (
            self.position_embedding(positions)
        )

        x = (
            token_embeddings
            + position_embeddings
        )

        x = self.embedding_dropout(x)

        for block in self.blocks:

            x = block(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    logits.size(-1)
                ),

                targets.reshape(-1),

                ignore_index=-100
            )

        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=0.8,
        top_k=50,
        stop_id=None
    ):

        if temperature <= 0:

            raise ValueError(
                "Temperature must be positive"
            )

        if top_k is not None and top_k < 1:

            raise ValueError(
                "top_k must be positive"
            )

        if max_new_tokens < 0:

            raise ValueError(
                "Invalid max_new_tokens"
            )

        if stop_id is not None and idx.size(0) != 1:

            raise ValueError(
                "EOS stopping requires batch size 1"
            )

        for _ in range(max_new_tokens):

            context = idx[
                :, -self.block_size:
            ]

            logits, _ = self(context)

            logits = (
                logits[:, -1, :]
                / temperature
            )

            if top_k is not None:

                k = min(
                    top_k,
                    logits.size(-1)
                )

                values, _ = torch.topk(
                    logits, k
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

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

            if stop_id is not None:

                if next_token.item() == stop_id:

                    break

        return idx

