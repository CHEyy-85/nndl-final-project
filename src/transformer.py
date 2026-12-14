"""Causal transformer for the state and mode estimates in Section 7 of the outline."""

import torch
from torch import nn
from torch.nn import functional as F

from src.generator import T, make_tokens


class CausalSelfAttention(nn.Module):
    """Each time step can use its own observation and all earlier ones."""

    def __init__(self, d_model, n_heads):
        super().__init__()

        # Split the model width evenly. With our defaults each head gets 32 features.
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError("n_heads must be positive and divide d_model evenly")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Each query scores the keys to decide how much of each value to use.
        # Compute all three projections in one matrix multiplication.
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)

    def forward(self, hidden):
        batch_size, steps, width = hidden.shape

        # Separate the three projections and split each one into heads.
        qkv = self.qkv(hidden)
        qkv = qkv.view(batch_size, steps, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)

        # PyTorch attention expects (batch, heads, time, features per head).
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # Include y_t when estimating x_t. Mask out everything after t.
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)

        # Put time back in the second dimension and combine the heads.
        attended = attended.transpose(1, 2)
        attended = attended.reshape(batch_size, steps, width)
        return self.output(attended)


class TransformerBlock(nn.Module):
    """One pre-LayerNorm block with two residual connections."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads)

        # Expand the feature width (128 -> 512 by default), then shrink it for the residual sum.
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, hidden):
        # Normalize before attention so the original features stay on the residual path.
        normalized = self.attention_norm(hidden)
        update = self.attention(normalized)
        hidden = hidden + update

        # The MLP processes each time step independently after attention mixes the history.
        normalized = self.mlp_norm(hidden)
        update = self.mlp(normalized)
        hidden = hidden + update
        return hidden


class FilterTransformer(nn.Module):
    """Estimate the current 2-D state and the log odds of mode b at every step."""

    def __init__(self, n_layers=4, d_model=128, n_heads=4):
        super().__init__()

        # Each token contains y_t, both flattened dynamics matrices, c and 1/nu.
        self.input_projection = nn.Linear(12, d_model)

        # A separate vector for each step lets the model learn when switches are likely.
        self.positions = nn.Parameter(torch.empty(T, d_model))
        nn.init.normal_(self.positions, std=0.02)

        # Create a separate set of weights for each block.
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(TransformerBlock(d_model, n_heads))

        self.final_norm = nn.LayerNorm(d_model)
        self.state_head = nn.Linear(d_model, 2)
        self.mode_head = nn.Linear(d_model, 1)

    def forward(self, tokens):
        """Map (B, steps, 12) to states (B, steps, 2) and logits (B, steps)."""
        steps = tokens.size(1)
        if steps > T:
            raise ValueError(f"Expected at most {T} time steps, got {steps}")

        # Keep the raw observation, including any outlier.
        hidden = self.input_projection(tokens)

        # A shorter sequence uses the first few positions, shared across the batch.
        hidden = hidden + self.positions[:steps]

        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)

        # Output index k lines up with batch["x"][:, k + 1] and batch["s"][:, k].
        x_hat = self.state_head(hidden)
        mode_logits = self.mode_head(hidden)

        # Remove only the last dimension so a batch of one still has a batch axis.
        mode_logits = mode_logits.squeeze(-1)
        return x_hat, mode_logits

    @torch.inference_mode()
    def predict(self, batch):
        """Return NumPy arrays for the shared evaluation code (README Section 5)."""
        # Build the same inputs as train_stream and match the model's device and dtype.
        tokens = make_tokens(batch)
        tokens = torch.from_numpy(tokens)
        tokens = tokens.to(self.input_projection.weight)
        x_hat, mode_logits = self(tokens)

        # Training uses the logits directly. For evaluation we want P(mode = b).
        p_b = torch.sigmoid(mode_logits)
        return {
            "x_hat": x_hat.cpu().numpy(),
            "p_b": p_b.cpu().numpy(),
        }
