Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU temperature at 78.9°C (mean), which is high but not yet reaching the 85°C threshold for thermal throttling in the knowledge document.

I concluded: thermal_throttling: thermal_throttling

It actually was: unknown: Someone hears loud fans; the workstation's GPU runs warm under full load but below any throttle point.

What tells them apart: The GPU temperature stayed around 78.6°C to 79.7°C over the last 15 minutes, which is warm but below the 85°C threshold for thermal throttling.; The GPU utilization was consistently at 98.6% to 99.2%, indicating it was working hard but not throttled.; The memory usage was at 59.1% of total memory (24.576 GB used out of 32.768 GB total), which is well under the total memory capacity and indicates no memory-related issue.

Applies when: GPU temperature stays between 78°C and 85°C for 15 minutes; GPU utilization remains above 98% for 15 minutes; Memory used stays under 60% of total memory for 15 minutes; No throttle reason is reported

Does not apply when: GPU temperature reaches or exceeds 85°C for 15 minutes; GPU utilization drops below 90% for 15 minutes; Memory used exceeds 80% of total memory for 15 minutes; Throttle reasons are reported

Next time: If the GPU runs warm under full load but remains below the thermal throttling threshold and shows no signs of memory or throttling issues, it is healthy and functioning normally.