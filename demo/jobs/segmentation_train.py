"""Runs on the simulated machine that overheats. A stand-in: it only prints a training log whose pace falls when
the simulated card slows itself down, and uses no GPU."""

import random
import time

SLOWS_AFTER_S, MINUTES = 60, 20


def main() -> None:
    started = time.monotonic()
    print("training on cuda:0, batch size 16")
    for step in range(10, 100_000, 10):
        elapsed = time.monotonic() - started
        if elapsed > MINUTES * 60:
            return
        pace = (4.1 if elapsed < SLOWS_AFTER_S else 1.5) + random.uniform(-0.1, 0.1)
        time.sleep(10 / pace)
        print(f"step {step}: loss {0.9 / (1 + step / 400):.3f}, {pace:.1f} it/s")


if __name__ == "__main__":
    main()
