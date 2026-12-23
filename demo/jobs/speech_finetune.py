"""Stuck before training: it retries a download from a host that doesn't resolve. The failures are real."""

import time
import urllib.request
from itertools import count
from urllib.error import URLError

DATASET = "https://datasets.lab.invalid/speech/train-00001-of-00012.tar"  # .invalid never resolves


def main() -> None:
    print("downloading the training set, 0 of 12 shards")
    for attempt in count(1):
        try:
            urllib.request.urlopen(DATASET, timeout=10)
        except URLError as error:
            print(f"attempt {attempt}: GET {DATASET} failed: {error.reason}; retrying in 5 s")
        time.sleep(5)


if __name__ == "__main__":
    main()
