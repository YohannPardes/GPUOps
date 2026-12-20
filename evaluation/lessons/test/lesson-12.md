Lesson: Low GPU Utilization Due to CPU Bottleneck

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: other: underutilization

It actually was: cpu_bottleneck: The rented A100 is starved by too few CPU workers.

What tells them apart: GPU utilization remains around 18% over 15 minutes with no spikes; Memory usage is stable at 30.0 GB (30.0% of 80.0 GB total); CPU utilization is consistently above 96% over 15 minutes; No throttle reasons are reported; Node is online and power and temperature are within normal ranges

Applies when: GPU utilization stays under 20% for 15 minutes; CPU utilization stays above 95% for 15 minutes; No throttle reasons are reported; Memory usage remains stable and under 40% of total

Does not apply when: GPU utilization is low but due to no workloads; CPU utilization is high but due to background processes; Memory usage is high but due to a memory leak

Next time: If GPU utilization is consistently low while CPU utilization is high and no throttle reasons are reported, it indicates a CPU bottleneck causing GPU underutilization.