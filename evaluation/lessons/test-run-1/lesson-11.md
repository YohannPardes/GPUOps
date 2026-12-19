Lesson: GPU idle with no active work

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: cpu_bottleneck: The CPU is not saturated enough to cause a bottleneck, but the low GPU utilization suggests the input pipeline may not be feeding data efficiently to the GPU.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization stayed consistently low (mean 2.1%) over the last 15 minutes; VRAM used remained stable at 0.8 GB; GPU temperature was consistently around 40.6°C; No throttle reasons were reported

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; GPU utilization is low but stable

Does not apply when: GPU utilization is high and fluctuating; VRAM used is growing over time; Throttle reasons are reported

Next time: If the GPU is warm but not throttling, and VRAM usage is stable and low, it is likely that the GPU is idle or not being utilized for any active work.