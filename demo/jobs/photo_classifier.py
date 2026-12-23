"""Slow data loader: every image is decompressed on one CPU thread, so the GPU waits for almost every batch."""

import os
import time
import zlib

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from demo.jobs.training import claim_share, small_net

BATCH, RAW_MB, MINUTES = 8, 48, 6


class Photos(Dataset[torch.Tensor]):  # type: ignore[misc]  # torch isn't installed where mypy runs
    def __init__(self) -> None:
        self._raw = zlib.compress(os.urandom(1024) * 1024 * RAW_MB, 1)  # one large compressed image

    def __len__(self) -> int:
        return 1_000_000

    def __getitem__(self, index: int) -> torch.Tensor:
        pixels = b""
        for _ in range(4):  # decoded at four scales
            pixels = zlib.decompress(self._raw)
        return torch.frombuffer(bytearray(pixels[: 3 * 128 * 128]), dtype=torch.uint8).view(3, 128, 128).float() / 255


def main() -> None:
    torch.set_num_threads(1)
    device = claim_share()
    net = small_net(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    print(f"DataLoader(batch_size={BATCH}, num_workers=0)")
    started = waiting = time.perf_counter()
    for step, images in enumerate(DataLoader(Photos(), batch_size=BATCH, num_workers=0), start=1):
        loaded = time.perf_counter()
        loss = nn.functional.cross_entropy(net(images.to(device)), torch.zeros(BATCH, dtype=torch.long, device=device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        done = time.perf_counter()
        data_s, gpu_s = loaded - waiting, done - loaded
        print(f"step {step}: loss {loss.item():.3f}, data {data_s:.2f} s, forward+backward {gpu_s:.3f} s")
        waiting = done
        if done - started > MINUTES * 60:
            return


if __name__ == "__main__":
    main()
