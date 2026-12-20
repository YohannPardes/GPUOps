Lesson: CPU Bottleneck Leading to GPU Underutilization

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: other: underutilization

It actually was: cpu_bottleneck: The rented A100 is starved by too few CPU workers.

What tells them apart: GPU utilization remains around 18% with no throttle reasons reported; Memory usage is stable at 30.0 GB (30.0% of 80.0 GB total); CPU utilization is consistently high at 97.1% to 98.4%; RAM usage is stable at 16384.0 MB (25.0% of 65536.0 MB total)

Applies when: CPU utilization stays above 95% for 15 minutes; GPU utilization remains below 20% with no throttle reasons reported; RAM usage stays under 25% of total for 15 minutes

Does not apply when: GPU utilization is low but CPU utilization is also low; GPU memory usage is consistently high and growing; Throttle reasons are reported

Next time: When CPU utilization is consistently high and GPU utilization is low with no throttle reasons, it indicates a CPU bottleneck limiting GPU performance.