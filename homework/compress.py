from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image

from .autoregressive import Autoregressive
from .bsq import Tokenizer

# Copilot and ChatGPT used to autocompete certain parts of this code.

class Compressor:
    def __init__(self, tokenizer: Tokenizer, autoregressive: Autoregressive):
        super().__init__()
        self.tokenizer = tokenizer
        self.autoregressive = autoregressive

    def _get_device(self) -> torch.device:
        try:
            return next(self.tokenizer.parameters()).device
        except StopIteration:
            return torch.device("cpu")


    @staticmethod
    def _pack_tokens(tokens: np.ndarray, bits: int) -> bytes:
        bit_buffer = 0
        bit_count = 0
        out_bytes = bytearray()

        for t in tokens:
            t = int(t)
            bit_buffer |= t << bit_count
            bit_count += bits
            while bit_count >= 8:
                out_bytes.append(bit_buffer & 0xFF)
                bit_buffer >>= 8
                bit_count -= 8

        if bit_count > 0:
            out_bytes.append(bit_buffer & 0xFF)

        return bytes(out_bytes)

    @staticmethod
    def _unpack_tokens(data: bytes, n_tokens: int, bits: int) -> np.ndarray:
        out = np.zeros(n_tokens, dtype=np.uint16)
        bit_buffer = 0
        bit_count = 0
        byte_idx = 0
        data_len = len(data)

        for i in range(n_tokens):
            while bit_count < bits and byte_idx < data_len:
                bit_buffer |= data[byte_idx] << bit_count
                bit_count += 8
                byte_idx += 1

            out[i] = bit_buffer & ((1 << bits) - 1)
            bit_buffer >>= bits
            bit_count -= bits

        return out

    def compress(self, x: torch.Tensor) -> bytes:
        """
        Compress the image into a torch.uint8 bytes stream (1D tensor).

        Use arithmetic coding.
        """
        device = self._get_device()
        x = x.to(device)
        x_in = (x * 2.0).unsqueeze(0)

        with torch.no_grad():
            indices = self.tokenizer.encode_index(x_in)

        indices = indices.squeeze(0)
        h_tokens, w_tokens = indices.shape
        codebook_bits = getattr(self.tokenizer, "codebook_bits", 10)
        flat = indices.reshape(-1).cpu().numpy().astype(np.uint16)

        # Pack tokens into bytes
        payload = self._pack_tokens(flat, codebook_bits)
        header = (
            int(h_tokens).to_bytes(2, "little")
            + int(w_tokens).to_bytes(2, "little")
            + int(codebook_bits).to_bytes(1, "little")
        )

        return header + payload

        raise NotImplementedError()

    def decompress(self, x: bytes) -> torch.Tensor:
        """
        Decompress a tensor into a PIL image.
        You may assume the output image is 150 x 100 pixels.
        """
        device = self._get_device()

        # Parse header 
        # optional code
        if len(x) < 5:
            raise ValueError("Compressed stream too short to contain header.")

        h_tokens = int.from_bytes(x[0:2], "little")
        w_tokens = int.from_bytes(x[2:4], "little")
        codebook_bits = x[4]
        payload = x[5:]

        n_tokens = h_tokens * w_tokens

        # Unpack tokens
        flat = self._unpack_tokens(payload, n_tokens, codebook_bits)
        indices = torch.from_numpy(flat.astype(np.int64)).reshape(1, h_tokens, w_tokens).to(device)
        # Decode via tokenizer
        with torch.no_grad():
            img = self.tokenizer.decode_index(indices)

        img = img.squeeze(0)
        img = img / 2.0

        return img
        raise NotImplementedError()


def compress(tokenizer: Path, autoregressive: Path, image: Path, compressed_image: Path):
    """
    Compress images using a pre-trained model.

    tokenizer: Path to the tokenizer model.
    autoregressive: Path to the autoregressive model.
    images: Path to the image to compress.
    compressed_image: Path to save the compressed image tensor.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk_model = cast(Tokenizer, torch.load(tokenizer, weights_only=False).to(device))
    ar_model = cast(Autoregressive, torch.load(autoregressive, weights_only=False).to(device))
    cmp = Compressor(tk_model, ar_model)

    x = torch.tensor(np.array(Image.open(image)), dtype=torch.uint8, device=device)
    cmp_img = cmp.compress(x.float() / 255.0 - 0.5)
    with open(compressed_image, "wb") as f:
        f.write(cmp_img)


def decompress(tokenizer: Path, autoregressive: Path, compressed_image: Path, image: Path):
    """
    Decompress images using a pre-trained model.

    tokenizer: Path to the tokenizer model.
    autoregressive: Path to the autoregressive model.
    compressed_image: Path to the compressed image tensor.
    images: Path to save the image to compress.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk_model = cast(Tokenizer, torch.load(tokenizer, weights_only=False).to(device))
    ar_model = cast(Autoregressive, torch.load(autoregressive, weights_only=False).to(device))
    cmp = Compressor(tk_model, ar_model)

    with open(compressed_image, "rb") as f:
        cmp_img = f.read()

    x = cmp.decompress(cmp_img)
    img = Image.fromarray(((x + 0.5) * 255.0).clamp(min=0, max=255).byte().cpu().numpy())
    img.save(image)


if __name__ == "__main__":
    from fire import Fire

    Fire({"compress": compress, "decompress": decompress})
