Lesson: Conclusion

Symptoms: GPU utilization is low; Node is idle despite cost

I concluded: cpu_bottleneck

It actually was: cpu_bottleneck

What tells them apart: CPU utilization stays above 96% for 15 minutes; RAM used remains at 16384.0 MB (25% of total 65536.0 MB); No throttle reason is reported

Applies when: CPU utilization is consistently above 95% for 15 minutes; RAM usage remains stable without growing over time; No GPU throttling or hardware errors are reported

Does not apply when: If the CPU utilization is low or fluctuating; If there is a memory leak or GPU throttling

Next time: If the CPU utilization is consistently high and the GPU is underutilized, it is likely a CPU bottleneck, and the workload is waiting for data to be processed.