Lesson: Conclusion

Symptoms: Both GPUs on lab-server show 0% usage. Is the server broken?

I concluded: unknown

It actually was: Someone sees zero GPU use on the two-GPU server, but no job is queued for it and both GPUs idle normally.

What tells them apart: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported

Applies when: When a node has multiple GPUs and no active workloads, and the GPUs show low utilization and stable memory usage with no signs of throttling or hardware errors

Does not apply when: When the node is running a job that uses only a subset of the GPUs, or when the job is scheduled to run on a different node

Next time: If a node has multiple GPUs and no active workloads, and the GPUs show low utilization and stable memory usage with no signs of throttling or hardware errors, it is likely that the node is idle or not being utilized for some reason.