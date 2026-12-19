Lesson: GPU idle due to job completion

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: cpu_bottleneck: The CPU is not saturated enough to cause a bottleneck, but the low GPU utilization suggests the input pipeline may not be feeding data efficiently to the GPU.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization stayed consistently low (mean 2.1%) over the last 15 minutes; VRAM used remained stable at 0.8 GB; GPU temperature was consistently around 40.6°C; No throttle reasons were reported; Power usage was stable and within normal operating limits; CPU utilization was moderate (mean 10.0%)

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; GPU utilization stays under 40% for 15 minutes; Temperature stays under 50°C for 15 minutes

Does not apply when: GPU utilization spikes above 40% for 15 minutes; VRAM used exceeds 80% of total for 15 minutes; Throttle reasons are reported; GPU temperature exceeds 50°C for 15 minutes

Next time: If the GPU is warm but not throttling, and the VRAM usage is stable and under 80% of the total, it is likely that the GPU is idle or running a low-intensity workload, and no further action is needed. However, if the job has completed, the GPU may simply be idle and no action is required.