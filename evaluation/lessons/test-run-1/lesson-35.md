Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: cpu_bottleneck: The CPU is not saturated enough to cause a bottleneck, but the low GPU utilization suggests the input pipeline may not be feeding data efficiently to the GPU.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization remains under 40% for 15 minutes; VRAM used stays under 1% of total for 15 minutes; no throttle reason is reported

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Does not apply when: GPU utilization is low but the job is still running and consuming data; GPU utilization is low but the job is not running

Next time: A warm GPU with low utilization and no throttle reasons is healthy and indicates the workload is complete or paused.