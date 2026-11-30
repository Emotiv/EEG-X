"""Learning rate schedule shared by pretraining and fine-tuning."""

import math


def warmup_cosine(progress, epochs, warmup, *, peak_lr, minimum_lr):
    if warmup and progress <= warmup:
        return peak_lr * progress / warmup
    ratio = min(1.0, (progress - warmup) / max(1.0, epochs - warmup))
    return minimum_lr + (peak_lr - minimum_lr) * 0.5 * (1 + math.cos(math.pi * ratio))
