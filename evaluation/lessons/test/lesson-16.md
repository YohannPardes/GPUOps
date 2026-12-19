Lesson: Conclusion

Symptoms: The node 'cloud-a100' has been running for hours with GPU utilization at 92.1% mean, but no job is reported as being processed.

I concluded: unknown

It actually was: unknown

What tells them apart: The GPU utilization is high, but VRAM usage is under 70% of total, and no throttling is reported.; CPU and RAM usage are low, indicating no active job processing.

Applies when: GPU utilization stays above 90% for 15 minutes; VRAM used stays under 70% of total VRAM; No throttling reason is reported; CPU usage stays under 15%; RAM used stays under 30% of total RAM

Does not apply when: If the GPU utilization is high but the VRAM usage is low; If the GPU is throttling due to thermal or power limits; If the CPU or RAM usage is high, indicating a bottleneck

Next time: If the GPU is heavily utilized but no job is being processed, and there is no throttling or resource exhaustion, it is likely that the node is idle or there is no active job assigned to it.