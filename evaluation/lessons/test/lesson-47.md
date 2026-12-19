Lesson: Conclusion

Symptoms: lab-server GPU 0 is almost out of memory and still climbing.

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used keeps growing over time while the work stays the same; memory_total_gb is 24.0 GB

Applies when: VRAM used keeps growing over time while the work stays the same; memory_total_gb is 24.0 GB

Does not apply when: GPU utilization is high; Throttling is reported

Next time: If VRAM usage increases over time while the workload remains the same, it is likely a memory leak.