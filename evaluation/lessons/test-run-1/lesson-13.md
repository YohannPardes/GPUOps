Lesson: CPU Bottleneck with Idle GPU

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: other: underutilization

It actually was: cpu_bottleneck: The rented A100 is starved by too few CPU workers.

What tells them apart: GPU utilization remains around 18% with no throttle reasons reported; CPU utilization is consistently above 96% over the last 15 minutes; Memory usage is stable at 30.0 GB (30.0% of 80.0 GB total) with no memory leaks; Node is online and not throttled, with temperatures and power within normal ranges

Applies when: CPU utilization stays above 95% for 15 minutes while GPU utilization remains below 20%; Memory usage stays under 35% of total GPU memory for 15 minutes; No throttle reasons are reported

Does not apply when: GPU utilization is below 20% but CPU utilization is below 90%; Memory usage exceeds 40% of total GPU memory for 15 minutes; Throttle reasons are reported

Next time: If CPU utilization is consistently above 95% and GPU utilization is below 20% with no throttle reasons, it indicates a CPU bottleneck causing the GPU to be idle.