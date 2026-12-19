Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU temperature at 78.9°C (mean), which is high but not yet reaching the 85°C threshold for thermal throttling.

I concluded: thermal_throttling: thermal_throttling

It actually was: unknown: Someone hears loud fans; the workstation's GPU runs warm under full load but below any throttle point.

What tells them apart: GPU temperature stayed below 85°C for 15 minutes, with a peak of 79.77°C.; No throttle reasons were reported.; GPU utilization was consistently at 98.6% to 99.3%; Memory usage was stable at 24.576 GB (59.13% of 32 GB total).

Applies when: VRAM used stays under 80% of total for 15 minutes.; No throttle reason is reported.; GPU temperature stays below 85°C for 15 minutes.

Does not apply when: If the GPU temperature reaches or exceeds 85°C and throttle reasons are reported.; If VRAM usage continues to grow over time while the workload remains the same.; If the GPU is underutilized but still overheating.

Next time: A GPU running warm under full load without reaching the thermal throttling threshold is healthy and does not require immediate action.