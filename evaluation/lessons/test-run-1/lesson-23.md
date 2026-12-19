Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: cpu_bottleneck: The CPU is not saturated enough to cause a bottleneck, but the low GPU utilization suggests the input pipeline may not be feeding data efficiently to the GPU.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization: mean 2.1% over 15 minutes; VRAM used: 0.8 GB (under 80% of 32 GB); Temperature: 40.6°C stable; No throttle reasons reported

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; GPU utilization is low (under 40%)

Does not apply when: GPU utilization is high (over 40%); Throttle reasons are reported; VRAM used stays over 80% of total for 15 minutes

Next time: If the GPU is warm but not throttling, and VRAM usage is stable and low, it is likely that the job has finished or is idle, and there is no underlying issue.