Lesson: CPU Bottleneck Due to High CPU Utilization

Symptoms: Training is much slower than expected

I concluded: unknown: unknown

It actually was: cpu_bottleneck: The data loader saturates the workstation's CPU and the GPU waits for batches.

What tells them apart: CPU utilization is at 98.71% (high); GPU utilization is at 21.65% (low); No throttle reasons are reported; Memory utilization is at 12.93% (low); Temperature is at 51.62°C (moderate)

Applies when: CPU utilization stays above 95% for 15 minutes; GPU utilization remains below 30%; No throttle reasons are reported; Memory utilization stays below 20% of total; Temperature remains below 60°C

Does not apply when: GPU utilization is above 30%; Throttle reasons are reported; Memory utilization is above 20% of total; Temperature is above 60°C; CPU utilization is below 95%

Next time: If the GPU is underutilized, not throttling, and the CPU is heavily utilized, it is likely a CPU bottleneck, not a GPU issue. Check the data loader or input pipeline for saturation.