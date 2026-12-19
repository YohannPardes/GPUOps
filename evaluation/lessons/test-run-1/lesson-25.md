Lesson: CPU Bottleneck Leading to GPU Underutilization

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: other: underutilization

It actually was: cpu_bottleneck: The rented A100 is starved by too few CPU workers.

What tells them apart: GPU utilization remains around 18% with no throttle reasons reported; Memory usage is stable at 30.0 GB (30.0% of 80.0 GB total); CPU utilization is consistently high at 97% over the last 15 minutes; Node is online and not throttled, with temperatures and power within normal ranges

Applies when: CPU utilization stays above 95% for 15 minutes while GPU utilization remains below 20%; Memory usage stays under 40% of total GPU memory for 15 minutes; No throttle reasons are reported; Node is online and temperatures/power are within normal ranges

Does not apply when: GPU utilization is below 20% but memory usage is above 40% of total GPU memory; Throttle reasons are reported; Node is offline or not reporting; GPU temperatures exceed safe thresholds

Next time: When CPU utilization is consistently high and GPU utilization is low with no throttle reasons, it indicates a CPU bottleneck limiting GPU performance.