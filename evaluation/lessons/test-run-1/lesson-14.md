Lesson: Warm GPU without throttle reasons is healthy

Symptoms: High GPU utilization; Moderate GPU memory usage; High GPU power consumption

I concluded: cuda_oom: cuda_oom

It actually was: unknown: Someone asks about the workstation, but every reading is normal.

What tells them apart: GPU utilization stayed around 85% for 15 minutes; memory_used_mb was consistently at 16384.0 MB (50% of total 32768.0 MB); GPU was not throttled (throttle_reasons: []); Temperature stayed around 67.6-68.7°C, which is within normal operating ranges for the GPU

Applies when: VRAM used stays under 50% of total for 15 minutes; No throttle reason is reported; GPU utilization stays around 80-90% for 15 minutes; Temperature stays within normal operating ranges (e.g., 60-70°C for most GPUs)

Does not apply when: VRAM used exceeds 80% of total for 15 minutes; Throttle reasons are reported; GPU utilization drops significantly below 50%; Temperature exceeds safe operating ranges (e.g., over 80°C)

Next time: A GPU with high utilization, moderate memory usage, and no throttle reasons is healthy and functioning normally.