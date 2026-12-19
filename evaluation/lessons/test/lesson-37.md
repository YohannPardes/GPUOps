Lesson: Conclusion

Symptoms: The node 'cloud-a100' has been running for hours without progress, as indicated by the operator report.

I concluded: insufficient_evidence

It actually was: unknown

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU usage is stable and under 12%

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU usage is stable and under 12%

Does not apply when: If the job is known to have memory leaks or if the CPU usage spikes beyond 12% and the job is expected to be CPU-bound

Next time: If the GPU is working hard (high utilization), but there is no memory leak, no throttling, and the CPU is not saturated, the issue is likely due to an application error or a logical bug in the job.