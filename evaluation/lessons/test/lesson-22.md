Lesson: GPU idle due to job completion is normal

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: cpu_bottleneck: The CPU is not saturated enough to cause a bottleneck, but the low GPU utilization suggests the input pipeline may not be feeding data efficiently to the GPU.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization stayed consistently low (mean 2.1%) over the last 15 minutes.; VRAM used was stable at 0.8 GB, which is well under the total VRAM available (32 GB).; GPU temperature was consistently around 40.6°C, which is well within safe operating limits.; No throttle reasons were reported during the time frame.; CPU utilization was moderate (mean 10.0%), not saturated, indicating the CPU was not a bottleneck.

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; GPU utilization is low (under 40%); CPU utilization is moderate (under 50%)

Does not apply when: GPU utilization is high (over 40%); Throttle reasons are reported; VRAM used stays over 80% of total for 15 minutes; CPU utilization is high (over 50%)

Next time: If the GPU is warm but not throttling, and VRAM usage is stable and low, it is a sign of a healthy GPU and no active workload. If the job has completed, the GPU will idle until a new workload is assigned.