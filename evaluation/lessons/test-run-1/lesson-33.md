Lesson: Warm GPU without Throttle Reasons is Healthy

Symptoms: node is idle; no processes or jobs assigned

I concluded: other: The node is idle and not performing any useful work.

It actually was: unknown: Someone worries about the cloud bill, but the rented A100 is busy and every reading is normal.

What tells them apart: GPU utilization stayed around 91-93% over the last 15 minutes; memory used was consistently at 56,320 MB (about 70% of the total 81,920 MB); temperature was around 62.6-63.7°C, which is within a normal range; no throttle reasons were reported; CPU usage was around 9-11%, which is low and not a bottleneck; RAM usage was around 16,384 MB (about 25% of the total 65,536 MB)

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU usage stays under 15% for 15 minutes; RAM usage stays under 30% of total for 15 minutes

Does not apply when: GPU utilization drops below 50% for 15 minutes; throttle reasons are reported; CPU usage stays above 30% for 15 minutes; RAM usage stays above 50% of total for 15 minutes

Next time: If the GPU is warm, but no throttle reasons are reported, and VRAM and RAM usage are within safe limits, it is healthy and not a cause for concern.