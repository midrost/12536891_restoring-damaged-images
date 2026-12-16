import torch
from torch import nn
from torch.nn import functional


class ConvolutionBlock(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Same call signature as GatedConvolutionBlock; this block ignores the mask
        return super().forward(features)


class GatedConvolution(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.feature_convolution = nn.Conv2d(
            input_channels, output_channels, kernel_size=3, padding=1, bias=False
        )
        self.normalization = nn.BatchNorm2d(output_channels)
        # The gate also sees the hole mask at this resolution (1 = hole, between 0 and 1
        # where the mask was averaged down), so it can tell filled-in areas from known ones
        self.gate_convolution = nn.Conv2d(input_channels + 1, output_channels, 3, padding=1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_convolution(torch.cat([features, mask], dim=1)))
        return functional.relu(self.normalization(self.feature_convolution(features))) * gate


class GatedConvolutionBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.first = GatedConvolution(input_channels, output_channels)
        self.second = GatedConvolution(output_channels, output_channels)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(features, mask), mask)


ARCHITECTURES = ("plain", "gated")


class InpaintingUNet(nn.Module):
    """Image height and width must be divisible by 16 (four pooling steps).

    The "gated" architecture replaces every convolution with a gated one that is given the
    hole mask, the "plain" one only receives the mask as a fourth input channel.
    """

    def __init__(self, base_channels: int = 64, architecture: str = "plain"):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}")
        block_class = GatedConvolutionBlock if architecture == "gated" else ConvolutionBlock
        # Input is the damaged RGB image plus the mask.
        channels = [4] + [base_channels * factor for factor in (1, 2, 4, 8, 16)]
        self.encoder_blocks = nn.ModuleList(
            block_class(channels[level], channels[level + 1]) for level in range(5)
        )
        decoder_levels = range(4, 0, -1)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(channels[level + 1], channels[level], kernel_size=2, stride=2)
            for level in decoder_levels
        )
        self.decoder_blocks = nn.ModuleList(
            block_class(2 * channels[level], channels[level]) for level in decoder_levels
        )
        self.output_convolution = nn.Conv2d(channels[1], 3, kernel_size=1)

    def forward(self, damaged_image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masks = [mask]
        for _ in range(4):
            masks.append(functional.avg_pool2d(masks[-1], kernel_size=2))

        features = torch.cat([damaged_image, mask], dim=1)
        skip_connections = []
        for block, level_mask in zip(self.encoder_blocks[:-1], masks[:-1], strict=True):
            features = block(features, level_mask)
            skip_connections.append(features)
            features = functional.max_pool2d(features, kernel_size=2)
        features = self.encoder_blocks[-1](features, masks[-1])

        for upsampler, block, skip, level_mask in zip(
            self.upsamplers,
            self.decoder_blocks,
            reversed(skip_connections),
            reversed(masks[:-1]),
            strict=True,
        ):
            features = block(torch.cat([skip, upsampler(features)], dim=1), level_mask)
        return torch.sigmoid(self.output_convolution(features))


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def composite_prediction(
    prediction: torch.Tensor, damaged_image: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return mask * prediction + (1.0 - mask) * damaged_image
