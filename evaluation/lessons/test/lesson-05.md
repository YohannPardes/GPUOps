Lesson: Conclusion

Symptoms: High GPU utilization; Moderate GPU memory usage; High GPU power consumption

I concluded: unknown

It actually was: unknown

What tells them apart: GPU utilization stayed around 85% for 15 minutes; Memory used stayed at 50% of total memory for 15 minutes; No throttling reasons were reported; CPU utilization stayed under 10% for 15 minutes; System memory usage stayed under 25% of total memory for 15 minutes

Applies when: GPU utilization stays above 80% for 15 minutes; Memory used stays under 50% of total memory for 15 minutes; No throttling reasons are reported; CPU utilization stays under 10% for 15 minutes; System memory usage stays under 25% of total memory for 15 minutes

Does not apply when: If the GPU utilization was consistently above 90% for 15 minutes and memory usage was above 80% of total memory; If the GPU was throttling due to thermal or power limits; If the CPU utilization was consistently above 20% for 15 minutes; If the system memory usage was consistently above 50% of total memory for 15 minutes

Next time: If the GPU utilization is high but not over 90%, memory usage is under 50% of total memory, and no throttling is reported, it is likely not a CUDA out-of-memory issue, and the high utilization may be due to the job's nature or workload.