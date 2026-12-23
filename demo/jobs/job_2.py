"""Memory leak: it keeps every step's activations, so memory grows until the same error as job 1."""

import time

import torch
from torch import nn

from demo.jobs.training import batch, claim_share, small_net


def main() -> None:
    device = claim_share()
    net = small_net(device)
    losses = []
    for step in range(1, 10_000):
        images, labels = batch(24, device)
        loss = nn.functional.cross_entropy(net(images), labels)
        losses.append(loss)  # the bug: this keeps the whole graph; it should be loss.item()
        held = torch.cuda.memory_allocated() / 1024**3
        print(f"step {step}: loss {loss.item():.3f}, {held:.1f} GB allocated")
        time.sleep(1.5)


if __name__ == "__main__":
    main()
