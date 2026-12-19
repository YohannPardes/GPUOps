Lesson: CPU Bottleneck Without GPU Throttling Is Common

Symptoms: Training is much slower than expected

I concluded: unknown: unknown

It actually was: cpu_bottleneck: The data loader saturates the workstation's CPU and the GPU waits for batches.

What tells them apart: CPU utilization stays at 98.71% for 15 minutes; GPU utilization is at 21.65%; No throttle reasons are reported; No active jobs are running; RAM usage is stable at 16384.0 MB

Applies when: CPU utilization stays above 95% for 15 minutes; GPU utilization is below 30%; No throttle reasons are reported; No active jobs are running; RAM usage stays under 80% of total RAM

Does not apply when: GPU utilization is above 80%; Throttle reasons are reported; Active jobs are running; RAM usage exceeds 80% of total RAM

Next time: If the CPU utilization is consistently high and the GPU utilization is low with no throttle reasons reported, it is likely a CPU bottleneck.