Lesson: Warm GPU without throttle reasons is healthy

Symptoms: node is idle; no processes or jobs assigned

I concluded: other: The node is idle and not performing any useful work.

It actually was: unknown: Someone worries about the cloud bill, but the rented A100 is busy and every reading is normal.

What tells them apart: GPU utilization: Stays around 91-92% for 15 minutes.; Memory used: Stays at 56320.0 MB (about 68.75% of total 81920.0 MB) for 15 minutes.; Temperature: Stays around 62.6-63.7°C for 15 minutes.; Throttle reasons: No throttle reason is reported.

Applies when: VRAM used stays under 80% of total for 15 minutes.; No throttle reason is reported.

Does not apply when: Memory used keeps growing over time while the work stays the same.; Throttle reasons are reported.

Next time: If the GPU is warm but not throttling, and VRAM usage is stable, it is likely healthy and working as expected.