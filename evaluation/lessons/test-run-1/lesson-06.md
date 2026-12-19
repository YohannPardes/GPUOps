Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU temperature at 78.9°C (mean), which is high but not yet reaching the 85°C threshold for thermal throttling.

I concluded: thermal_throttling: thermal_throttling

It actually was: unknown: Someone hears loud fans; the workstation's GPU runs warm under full load but below any throttle point.

What tells them apart: GPU temperature stayed below 85°C for 15 minutes; no throttle reason is reported; VRAM used stayed under 80% of total for 15 minutes; GPU utilization remained above 95% for 15 minutes

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; GPU utilization remains above 95% for 15 minutes; temperature remains below 85°C for 15 minutes

Does not apply when: GPU temperature reaches or exceeds 85°C and throttle reasons are reported; memory usage grows over time while the workload remains the same; GPU utilization drops below 90% while the workload remains the same; GPU is underpowered or has a faulty fan

Next time: A GPU running warm under full load without reaching the thermal throttling threshold is healthy and does not require intervention.