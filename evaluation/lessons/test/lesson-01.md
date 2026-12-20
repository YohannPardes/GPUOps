Lesson: CPU Bottleneck Leading to Low GPU Utilization

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: other: underutilization

It actually was: cpu_bottleneck: The rented A100 is starved by too few CPU workers.

What tells them apart: GPU utilization remains around 18% with no throttle reasons reported; Memory usage is stable at 30.0 GB (30.0% of 80.0 GB total); CPU utilization is consistently high at 97.1% to 98.4%; RAM usage is stable at 16384.0 MB (25.0% of 65536.0 MB total)

Applies when: GPU utilization stays below 20% for 15 minutes with no throttle reasons; CPU utilization remains above 95% for 15 minutes; RAM usage stays below 25% of total RAM for 15 minutes; Memory usage remains stable without growth over time

Does not apply when: GPU utilization is low but accompanied by high memory usage or memory leaks; GPU utilization is low but accompanied by thermal or power throttling; GPU utilization is low but accompanied by hardware errors or node offline status; GPU utilization is low but accompanied by application errors or CUDA out of memory

Next time: If GPU utilization is low with no throttle reasons, and CPU utilization is high while memory and RAM usage are stable, it indicates a CPU bottleneck is starving the GPU of work.