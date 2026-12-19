Lesson: Conclusion

Symptoms: GPU utilization is 0%; Minimal GPU memory usage

I concluded: unknown

It actually was: unknown

What tells them apart: GPU utilization is under 1.5% for 15 minutes; VRAM used stays under 2% of total for 15 minutes; No throttling reason is reported; Temperatures are within normal ranges; CPU utilization is under 12% for 15 minutes

Applies when: GPU utilization is under 1.5% for 15 minutes; VRAM used stays under 2% of total for 15 minutes; No throttling reason is reported; CPU utilization is under 12% for 15 minutes; Temperatures are within normal ranges

Does not apply when: If there is a known job that is scheduled to run on the lab-server GPUs; If the GPUs are being used for a task that is not visible in the telemetry (e.g., background processes or hidden workloads); If the GPUs are being used for tasks that are not monitored by the telemetry system

Next time: If the GPUs are idle and no jobs are queued for them, it is likely that the GPUs are not being utilized due to a lack of work or scheduling issues.