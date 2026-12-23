"""Out of memory at once: training fits, the validation batch doesn't."""

import time

import torch
from torch import nn

from demo.jobs.training import batch, claim_share, small_net


def main() -> None:
    device = claim_share()
    net = small_net(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    for step in range(1, 21):
        images, labels = batch(32, device)
        loss = nn.functional.cross_entropy(net(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        held = torch.cuda.memory_allocated() / 1024**3
        print(f"step {step}: loss {loss.item():.3f}, {held:.1f} GB allocated")
        time.sleep(1)
    print("epoch 1 done, validating with batch size 4096")
    images, labels = batch(4096, device)
    print(f"validation loss {nn.functional.cross_entropy(net(images), labels).item():.3f}")


if __name__ == "__main__":
    main()
