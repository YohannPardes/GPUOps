Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU temperature at 78.9°C (mean), which is high but not yet reaching the 85°C threshold for thermal throttling

I concluded: thermal_throttling: thermal_throttling

It actually was: unknown: Someone hears loud fans; the workstation's GPU runs warm under full load but below any throttle point.

What tells them apart: The GPU temperature stayed below 80°C for 15 minutes; No throttle reasons were reported; The memory usage was stable at 24.5 GB, which is under the 32 GB total memory

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported

Does not apply when: The GPU temperature exceeds 85°C and throttle reasons are reported; Memory usage keeps growing over time while the work stays the same

Next time: If the GPU runs warm under full load but below any throttle point, it is healthy and does not require immediate action.