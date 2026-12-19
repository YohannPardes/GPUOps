Lesson: Warm GPU without Throttle Reasons is Healthy

Symptoms: node is idle; no processes or jobs assigned

I concluded: other: The node is idle and not performing any useful work.

It actually was: unknown: Someone worries about the cloud bill, but the rented A100 is busy and every reading is normal.

What tells them apart: GPU utilization stayed around 91-93% over the last 15 minutes; memory used was consistently at 54.9% of total; temperature was around 62.6°C; power consumption was around 280.25 W; no throttle reasons were reported; CPU usage was around 10.7%; RAM used was around 16,384 MB out of 65,536 MB

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; GPU utilization is high but not over 95%; CPU usage stays under 20% for 15 minutes; RAM used stays under 80% of total for 15 minutes

Does not apply when: GPU utilization drops below 50% for 15 minutes; throttle reasons are reported; VRAM used exceeds 80% of total for 15 minutes; CPU usage exceeds 20% for 15 minutes; RAM used exceeds 80% of total for 15 minutes

Next time: If the GPU is warm, but no throttle reasons are reported, and VRAM and RAM usage are within normal limits, it is healthy and not indicative of a problem.