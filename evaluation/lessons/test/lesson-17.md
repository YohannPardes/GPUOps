Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU temperature at 78.9°C (mean), which is high but not yet reaching the 85°C threshold for thermal throttling.

I concluded: thermal_throttling: thermal_throttling

It actually was: unknown: Someone hears loud fans; the workstation's GPU runs warm under full load but below any throttle point.

What tells them apart: GPU temperature stayed below 85°C for 15 minutes; no throttle reasons were reported; VRAM used stayed under 80% of total for 15 minutes; GPU utilization remained high at 98.6-99.3%

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; GPU utilization remains high (98-100%) without any signs of throttling

Does not apply when: GPU temperature reaches or exceeds 85°C and throttle reasons are reported; VRAM usage keeps growing over time while the work stays the same; GPU utilization drops significantly, indicating a potential CPU bottleneck or workload issue

Next time: A GPU running warm under full load without any signs of throttling or memory issues is healthy and performing as expected.