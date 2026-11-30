from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _seeded_generator(seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _hydra_random_kwargs(seed: int | None) -> dict:
    generator = _seeded_generator(seed)
    return {} if generator is None else {"generator": generator}


class ChannelWiseHydraMultivariateGPU(nn.Module):
    """Channel-wise Hydra transform with one grouped convolution per EEG channel."""

    def __init__(
        self,
        input_length: int,
        num_channels: int,
        k: int = 8,
        g: int = 64,
        max_num_channels: int = 8,
        seed: int | None = None,
        kernel_size: int = 15,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        self.num_channels = int(num_channels)
        self.k = int(k)
        self.g = int(g)
        self.kernel_size = int(kernel_size)
        self.eps = float(eps)
        if self.kernel_size <= 1:
            raise ValueError("kernel_size must be > 1")
        if self.g < 2 or self.g % 2 != 0:
            raise ValueError("channelwise Hydra requires g to be an even value >= 2")
        random_kwargs = _hydra_random_kwargs(seed)

        max_exponent = np.log2((input_length - 1) / (self.kernel_size - 1))
        dilations = 2 ** torch.arange(int(max_exponent) + 1)
        paddings = torch.div((self.kernel_size - 1) * dilations, 2, rounding_mode="floor").int()
        self.register_buffer("dilations", dilations)
        self.register_buffer("paddings", paddings)
        self.dilation_values = tuple(int(value) for value in dilations.tolist())
        self.padding_values = tuple(int(value) for value in paddings.tolist())
        self.num_dilations = len(self.dilations)

        self.divisor = min(2, self.g)
        self.h = self.g // self.divisor

        weight = torch.randn(
            self.num_dilations,
            self.divisor,
            self.k * self.h,
            1,
            self.kernel_size,
            **random_kwargs,
        )
        weight = weight - weight.mean(-1, keepdims=True)
        weight = weight / weight.abs().sum(-1, keepdims=True)
        self.register_buffer("W", weight)

        self.output_channels = self.h * self.num_channels
        self.num_features = self.num_dilations * self.divisor * self.k * self.output_channels * 2

    def batch(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        num_examples = x.shape[0]
        if num_examples <= batch_size:
            return self(x)

        outputs = []
        for batch in torch.arange(num_examples, device=x.device).split(batch_size):
            outputs.append(self(x[batch]))
        return torch.cat(outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_examples = x.shape[0]
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"ChannelWiseHydraMultivariateGPU expected {self.num_channels} channels, "
                f"got {x.shape[1]}"
            )
        diff_x = torch.diff(x)
        outputs = []

        for dilation_index in range(self.num_dilations):
            dilation = self.dilation_values[dilation_index]
            padding = self.padding_values[dilation_index]

            for diff_index in range(self.divisor):
                signal = x if diff_index == 0 else diff_x
                signal = signal.unsqueeze(2).expand(-1, -1, self.h, -1)
                signal = signal.reshape(num_examples, self.output_channels, -1)
                weight = self.W[dilation_index, diff_index].repeat(self.num_channels, 1, 1)

                transformed = F.conv1d(
                    signal,
                    weight,
                    dilation=dilation,
                    padding=padding,
                    groups=self.output_channels,
                ).view(num_examples, self.num_channels, self.h, self.k, -1)

                max_values, max_indices = transformed.max(3)
                count_max = transformed.new_zeros(num_examples, self.num_channels, self.h, self.k)
                count_max.scatter_add_(-1, max_indices, max_values)

                min_indices = transformed.argmin(3)
                count_min = transformed.new_zeros(num_examples, self.num_channels, self.h, self.k)
                count_min.scatter_add_(-1, min_indices, torch.ones_like(max_values))

                outputs.append(count_max)
                outputs.append(count_min)

        features = torch.cat(
            [output.reshape(num_examples, self.num_channels, -1) for output in outputs], 2
        )
        features = features.reshape(num_examples, -1)
        return features.clamp_min(self.eps).sqrt()
