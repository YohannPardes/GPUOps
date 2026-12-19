Lesson: Warm GPU without Throttle Reasons is Healthy

Symptoms: High GPU utilization; Moderate GPU memory usage; High GPU power consumption

I concluded: cuda_oom: cuda_oom

It actually was: unknown: Someone asks about the workstation, but every reading is normal.

What tells them apart: GPU utilization stayed around 84.6% to 85.3% over the last 15 minutes; Memory used was 16384.0 MB (50% of total 32768.0 MB); GPU temperature ranged from 67.6°C to 68.7°C; Power consumption was around 371.5 W to 375.8 W; No throttle reasons were reported

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported

Does not apply when: Memory usage keeps growing over time while the work stays the same; Throttling reasons are reported

Next time: If the GPU is warm but not throttling, and memory usage is stable and under 80% of total, it is likely operating within normal parameters.