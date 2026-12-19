Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU utilization is 0%; Minimal GPU memory usage

I concluded: other: The GPUs are not being utilized due to a lack of work or scheduling issues.

It actually was: unknown: Someone sees zero GPU use on the two-GPU server, but no job is queued for it and both GPUs idle normally.

What tells them apart: GPU temperatures are within normal ranges (36.2°C to 38.8°C); No throttle reasons are reported

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported

Does not apply when: GPU utilization is 0% but temperatures are above 40°C; Throttle reasons are reported

Next time: If the GPU is warm but not throttled and memory usage is low, it is healthy and not under load.