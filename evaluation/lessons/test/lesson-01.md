Lesson: Conclusion

Symptoms: Training is much slower than expected

I concluded: cpu_bottleneck

It actually was: cpu_bottleneck

What tells them apart: CPU utilization stays above 97% for 15 minutes; GPU utilization remains below 23%; No throttling reason is reported

Applies when: CPU utilization stays above 97% for 15 minutes; GPU utilization remains below 23%; No throttling reason is reported

Does not apply when: If the GPU utilization is high and the CPU is not saturated; If the GPU is throttling due to thermal or power limits; If the CPU utilization is low, and the GPU is underutilized due to other reasons

Next time: If the CPU is saturated and the GPU is underutilized with no throttling reported, it is likely a CPU bottleneck.