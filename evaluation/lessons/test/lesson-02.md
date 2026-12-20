Lesson: Warm GPU without throttle reasons is healthy

Symptoms: High GPU utilization; Moderate GPU memory usage; High GPU power consumption

I concluded: cuda_oom: cuda_oom

It actually was: unknown: Someone asks about the workstation, but every reading is normal.

What tells them apart: GPU utilization stayed around 85% for 15 minutes; memory_used_mb was consistently at 16384.0 MB (50% of total memory); GPU temperature was around 67.6-68.7°C with no throttling reported

Applies when: VRAM used stays under 50% of total for 15 minutes; No throttle reason is reported; GPU utilization is around 85% for 15 minutes; Temperature stays within normal range (around 67-68°C)

Does not apply when: VRAM used exceeds 80% of total for 15 minutes; Throttle reasons are reported; GPU utilization is over 90% for 15 minutes; Temperature exceeds 70°C

Next time: A GPU with high utilization, moderate memory usage, and no throttling is healthy and functioning normally.