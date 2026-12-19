Lesson: Conclusion

Symptoms: The node 'cloud-a100' has been running for hours without progress, as indicated by the operator report.

I concluded: The job is likely experiencing an application error or logical bug, as the GPU is working hard, memory usage is stable and under 80% of total, there is no throttling, and CPU usage is stable and under 12%. These metrics do not indicate memory leaks, thermal throttling, power throttling, or CPU bottlenecks. The issue is likely due to a bug in the job's own code or configuration.

It actually was: unknown

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU usage is stable and under 12%

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU usage is stable and under 12%

Does not apply when: If the job is known to have memory leaks or is expected to use more memory over time; If the job is known to be CPU-bound and the CPU usage is expected to be high; If the job is known to have bugs or logical errors that cause it to hang or not make progress

Next time: If the GPU is working hard, memory usage is stable and under 80% of total, and there are no signs of throttling or CPU saturation, the issue is likely due to an application error or a logical bug in the job itself.