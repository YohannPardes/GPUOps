Lesson: Conclusion

Symptoms: The node 'cloud-a100' has been running for hours without progress, as indicated by the operator report.

I concluded: unknown

It actually was: unknown

What tells them apart: The GPU utilization is consistently high (91.6% to 92.3%) but not at full capacity, and no memory leaks or out-of-memory issues are observed.; No thermal or power throttling is reported.; CPU usage is low (under 11%) and stable.; The node is online and reporting normally.

Applies when: GPU utilization stays above 90% for 15 minutes; VRAM used stays under 80% of total for 15 minutes; No throttle reasons are reported; CPU usage stays under 10% for 15 minutes

Does not apply when: If the job is known to have a memory leak or is expected to use more memory; If the job is known to be CPU-bound or the CPU is saturated; If the GPU is known to be throttling due to thermal or power limits

Next time: If the GPU is working hard, VRAM is stable, no throttling is reported, and CPU usage is low, the issue is likely due to an application error or a logical bug in the job.