"""What the demo's GPU jobs share. They run in an environment with torch, not in GPUOps' own."""

import torch
from torch import nn

GB = 1024**3
SHARE_GB = 14.0  # the jobs ask GPUOps for 15 GB, and keep to it: the desktop and Ollama use the same GPU
CLASSES = 10


def claim_share() -> torch.device:
    """The GPU, with this process limited to its share. Going over it is a real CUDA out-of-memory error."""
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(SHARE_GB * GB / total)
    device = torch.device("cuda:0")
    print(f"training on {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    return device


def small_net(device: torch.device) -> nn.Module:
    layers = [nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, CLASSES)).to(device)


def batch(size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Random 128x128 images and their labels."""
    return torch.randn(size, 3, 128, 128, device=device), torch.randint(0, CLASSES, (size,), device=device)
