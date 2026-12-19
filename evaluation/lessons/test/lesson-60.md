Lesson: Conclusion

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: unknown

It actually was: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: VRAM used stays under 80% of total for 15 minutes; GPU utilization stays under 40% for 15 minutes; No throttle reason is reported

Applies when: The GPU utilization is consistently low (under 40%) and VRAM usage is stable (under 80% of total) for at least 15 minutes.; No throttling reasons are reported.; CPU utilization is moderate (under 20%) for at least 15 minutes.

Does not apply when: The job is expected to have low GPU utilization due to its nature (e.g., inference, small batch size, or idle state).; The GPU is not being used for the job, but the job is still running (e.g., waiting for input or output).

Next time: If the GPU utilization is consistently low and VRAM usage is stable for at least 15 minutes, and no throttling is reported, consider that the job may have finished or is waiting for input, rather than being stalled due to a bottleneck.