"""A wrong path: the dataset file doesn't exist."""

import time
from pathlib import Path

from demo.jobs.training import claim_share, small_net


def main() -> None:
    small_net(claim_share())
    print("model ready, loading the dataset")
    time.sleep(10)
    print(f"{len(Path('data/imagenet-mini/train.index').read_bytes())} bytes read")


if __name__ == "__main__":
    main()
