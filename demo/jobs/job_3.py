"""A bug that looks like a GPU fault: one label is outside the class range, which trips an assert on the GPU."""

import time

from torch import nn

from demo.jobs.training import CLASSES, batch, claim_share, small_net


def main() -> None:
    device = claim_share()
    net = small_net(device)
    for step in range(1, 100):
        images, labels = batch(32, device)
        if step == 20:
            labels[7] = CLASSES  # valid labels are 0 to CLASSES - 1
        loss = nn.functional.cross_entropy(net(images), labels)
        loss.backward()
        print(f"step {step}: loss {loss.item():.3f}")
        time.sleep(1)


if __name__ == "__main__":
    main()
