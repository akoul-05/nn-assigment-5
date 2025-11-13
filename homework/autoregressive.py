import abc

import torch
import torch.nn as nn
import torch.nn.functional as F

# Copilot and ChatGPT used to autocompete certain parts of this code.

def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "AutoregressiveModel"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


class Autoregressive(abc.ABC):
    """
    Base class for all autoregressive models.
    Implement a specific model below.
    """

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Take a tensor x (B, h, w) if integers as input.
        Produce a probability over the next token as an output (B, h, w, n_token).
        Make sure the model is auto-regressive:
          - The first output result[:, 0, 0] does not depend on any input
          - The second output result[:, 0, 1] depends only on x[:, 0, 0]
          - etc.

        Hint 1: Flatten the tensor into a sequence.
        Hint 2: A positional embedding can help, but is not required.
        Hint 3: You need to shift the input sequence by 1 position. Do this after embedding the
                values, and before passing them through your model. (torch.concat or
                torch.nn.ConstantPad1d both work)
        """
        

    def generate(self, B: int = 1, h: int = 30, w: int = 20, device=None) -> torch.Tensor:  # noqa
        """
        Use your generative model to produce B new token images of size (B, h, w) and type (int/long).
        """


class AutoregressiveModel(torch.nn.Module):
    """
    Implement an auto-regressive model.
    The input is a set of patch tokens (integers), the output is an image of probability.
    You need to implicitly shift your inputs by one position in the forward pass.
    Make sure n_tokens matches your BSQ dimension (2**codebook_bits_).

    Hint: You will need the torch.nn.Embedding function
    Hint: You can use torch.nn.TransformerEncoderLayer if you'd like
    Hint: You can complete this homework without using positional embeddings
    """

    def __init__(self, d_latent: int = 128, n_tokens: int = 2**10):
        super().__init__()
        self.d_latent = d_latent
        self.n_tokens = n_tokens

        # Maximum sequence length (for 30x20 = 600, this is enough margin)
        self.max_seq_len = 1024

        # Token embedding
        self.token_emb = nn.Embedding(n_tokens, d_latent)

        # Positional embedding (1, T, d)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_seq_len, d_latent))

        # Transformer encoder with causal mask
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_latent,
            nhead=4,
            dim_feedforward=4 * d_latent,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # Output head to logits over tokens
        self.to_logits = nn.Linear(d_latent, n_tokens)

       # raise NotImplementedError()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, h, w = x.shape
        T = h * w

        # Flatten to (B, T)
        seq = x.reshape(B, T).long()

        # Token embeddings: (B, T, d)
        tok = self.token_emb(seq)

        # Shift right by 1: prepend a learned "start" vector (zero here)
        pad_tok = torch.zeros(B, 1, self.d_latent, device=tok.device, dtype=tok.dtype)
        shifted = torch.cat([pad_tok, tok[:, :-1, :]], dim=1)  # (B, T, d)

        # Add positional embeddings
        if T > self.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}")
        shifted = shifted + self.pos_emb[:, :T, :]

        # Causal mask: (T, T), True means "masked" (no attention)
        causal_mask = torch.triu(
            torch.ones(T, T, device=tok.device, dtype=torch.bool),
            diagonal=1,
        )

        # Transformer encoder
        hidden = self.transformer(shifted, mask=causal_mask)  # (B, T, d_latent)

        # Project to logits over tokens
        logits = self.to_logits(hidden)  # (B, T, n_tokens)
        logits = logits.reshape(B, h, w, self.n_tokens)

        extra_losses: dict[str, torch.Tensor] = {}
        return logits, extra_losses
        raise NotImplementedError()

    def generate(self, B: int = 1, h: int = 30, w: int = 20, device=None) -> torch.Tensor:  # noqa
        if device is None:
            device = next(self.parameters()).device

        T = h * w
        tokens = torch.zeros(B, h, w, dtype=torch.long, device=device)

        for t in range(T):
            logits, _ = self.forward(tokens)
            logits_flat = logits.reshape(B, T, self.n_tokens)
            logits_t = logits_flat[:, t, :]

            probs = F.softmax(logits_t, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
            tokens.view(B, T)[:, t] = next_token

        return tokens

        raise NotImplementedError()
