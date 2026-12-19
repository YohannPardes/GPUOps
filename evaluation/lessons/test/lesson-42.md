Lesson: Conclusion

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: cpu_bottleneck

It actually was: cpu_bottleneck

What tells them apart: CPU utilization stays above 96% for 15 minutes; RAM used remains constant at 16384.0 MB (25% of total 65536.0 MB); No throttle reason is reported on the GPU

Applies when: CPU utilization is consistently above 95% for 15 minutes; RAM usage remains stable and under 25% of total; No throttling or hardware errors are reported

Does not apply when: If the CPU utilization is low or fluctuating; If memory usage is growing over time; If the GPU is throttled or there are hardware errors reported

Next time: If the CPU is consistently high and the GPU is idle or underutilized, it is likely a CPU bottleneck.