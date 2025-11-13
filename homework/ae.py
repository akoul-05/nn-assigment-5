import abc

import torch

# Copilot and ChatGPT used to autocompete certain parts of this code.

def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "PatchAutoEncoder"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


def hwc_to_chw(x: torch.Tensor) -> torch.Tensor:
    """
    Convert an arbitrary tensor from (H, W, C) to (C, H, W) format.
    This allows us to switch from trnasformer-style channel-last to pytorch-style channel-first
    images. Works with or without the batch dimension.
    """
    dims = list(range(x.dim()))
    dims = dims[:-3] + [dims[-1]] + [dims[-3]] + [dims[-2]]
    return x.permute(*dims)


def chw_to_hwc(x: torch.Tensor) -> torch.Tensor:
    """
    The opposite of hwc_to_chw. Works with or without the batch dimension.
    """
    dims = list(range(x.dim()))
    dims = dims[:-3] + [dims[-2]] + [dims[-1]] + [dims[-3]]
    return x.permute(*dims)


class PatchifyLinear(torch.nn.Module):
    """
    Takes an image tensor of the shape (B, H, W, 3) and patchifies it into
    an embedding tensor of the shape (B, H//patch_size, W//patch_size, latent_dim).
    It applies a linear transformation to each input patch

    Feel free to use this directly, or as an inspiration for how to use conv the the inputs given.
    """

    def __init__(self, patch_size: int = 25, latent_dim: int = 128):
        super().__init__()
        self.patch_conv = torch.nn.Conv2d(3, latent_dim, patch_size, patch_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, H, W, 3) an image tensor dtype=float normalized to -1 ... 1

        return: (B, H//patch_size, W//patch_size, latent_dim) a patchified embedding tensor
        """
        return chw_to_hwc(self.patch_conv(hwc_to_chw(x)))


class UnpatchifyLinear(torch.nn.Module):
    """
    Takes an embedding tensor of the shape (B, w, h, latent_dim) and reconstructs
    an image tensor of the shape (B, w * patch_size, h * patch_size, 3).
    It applies a linear transformation to each input patch

    Feel free to use this directly, or as an inspiration for how to use conv the the inputs given.
    """

    def __init__(self, patch_size: int = 25, latent_dim: int = 128):
        super().__init__()
        self.unpatch_conv = torch.nn.ConvTranspose2d(latent_dim, 3, patch_size, patch_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, w, h, latent_dim) an embedding tensor

        return: (B, H * patch_size, W * patch_size, 3) a image tensor
        """
        return chw_to_hwc(self.unpatch_conv(hwc_to_chw(x)))


class PatchAutoEncoderBase(abc.ABC):
    @abc.abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode an input image x (B, H, W, 3) into a tensor (B, h, w, bottleneck),
        where h = H // patch_size, w = W // patch_size and bottleneck is the size of the
        AutoEncoders bottleneck.
        """

    @abc.abstractmethod
    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode a tensor x (B, h, w, bottleneck) into an image (B, H, W, 3),
        We will train the auto-encoder such that decode(encode(x)) ~= x.
        """


class PatchAutoEncoder(torch.nn.Module, PatchAutoEncoderBase):
    """
    Implement a PatchLevel AutoEncoder

    Hint: Convolutions work well enough, no need to use a transformer unless you really want.
    Hint: See PatchifyLinear and UnpatchifyLinear for how to use convolutions with the input and
          output dimensions given.
    Hint: You can get away with 3 layers or less.
    Hint: Many architectures work here (even a just PatchifyLinear / UnpatchifyLinear).
          However, later parts of the assignment require both non-linearities (i.e. GeLU) and
          interactions (i.e. convolutions) between patches.
    """

    class PatchEncoder(torch.nn.Module):
        """
        (Optionally) Use this class to implement an encoder.
                     It can make later parts of the homework easier (reusable components).
        """

        def __init__(self, patch_size: int, latent_dim: int, bottleneck: int):
            super().__init__()
            self.patch_size = patch_size
            self.latent_dim = latent_dim
            self.bottleneck = bottleneck

            #patchify from image -> patch grid features
            self.patchify = PatchifyLinear(patch_size=patch_size, latent_dim=latent_dim)
            # Then, operate on the patch grid with convs to go latent_dim -> bottleneck
            self.conv = torch.nn.Sequential(
                torch.nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1),
                torch.nn.GELU(),
                torch.nn.Conv2d(latent_dim, bottleneck, kernel_size=3, padding=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patchs = self.patchify(x)
            patches_ = hwc_to_chw(patchs)
            encoded_ = self.conv(patches_)
            encoded = chw_to_hwc(encoded_)
            return encoded

            #raise NotImplementedError()

    class PatchDecoder(torch.nn.Module):
        def __init__(self, patch_size: int, latent_dim: int, bottleneck: int):
            super().__init__()
            self.patch_size = patch_size
            self.latent_dim = latent_dim
            self.bottleneck = bottleneck

            # First, operate on the patch grid again with convs to go
            # bottleneck -> latent_dim, still on the low-res grid.
            self.conv = torch.nn.Sequential(
                torch.nn.Conv2d(bottleneck, latent_dim, kernel_size=3, padding=1),
                torch.nn.GELU(),
                torch.nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1),
            )

            # Then, unpatchify from patch grid features -> image
            self.unpatchify = UnpatchifyLinear(patch_size=patch_size, latent_dim=latent_dim)

            #raise NotImplementedError()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_chw = hwc_to_chw(x)

            # Convs on patch grid: (B, latent_dim, h, w)
            features_chw = self.conv(x_chw)

            # Back to channel-last for UnpatchifyLinear: (B, h, w, latent_dim)
            features = chw_to_hwc(features_chw)

            # Unpatchify: (B, H, W, 3)
            img = self.unpatchify(features)

            # Optionally squash output to [-1, 1]; you can also omit tanh if you prefer.
            img = torch.tanh(img)
            return img
            #raise NotImplementedError()

    def __init__(self, patch_size: int = 25, latent_dim: int = 128, bottleneck: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.bottleneck = bottleneck

        self.encoder = PatchAutoEncoder.PatchEncoder(
            patch_size=patch_size,
            latent_dim=latent_dim,
            bottleneck=bottleneck,
        )
        self.decoder = PatchAutoEncoder.PatchDecoder(
            patch_size=patch_size,
            latent_dim=latent_dim,
            bottleneck=bottleneck,
        )

        #raise NotImplementedError()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Return the reconstructed image and a dictionary of additional loss terms you would like to
        minimize (or even just visualize).
        You can return an empty dictionary if you don't have any additional terms.
        """
        z = self.encode(x)
        recon = self.decode(z)

        # No additional regularizers for now; trainer will compute reconstruction loss.
        extra_losses: dict[str, torch.Tensor] = {}
        return recon, extra_losses
        #raise NotImplementedError()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
        raise NotImplementedError()

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)
        raise NotImplementedError()
