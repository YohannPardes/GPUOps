"""Healthy: two minutes at full load, then it ends normally."""

import time

import torch
from torch import nn

from demo.jobs.training import batch, claim_share, small_net

SECONDS = 120


def main() -> None:
    device = claim_share()
    net = small_net(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    started, step = time.monotonic(), 0
    while time.monotonic() - started < SECONDS:
        chunk = time.monotonic()
        for _ in range(50):
            images, labels = batch(256, device)
            loss = nn.functional.cross_entropy(net(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        step += 50
        print(f"step {step}: loss {loss.item():.3f}, {50 / (time.monotonic() - chunk):.1f} it/s")
    print("training finished, model saved")


if __name__ == "__main__":
    main()
