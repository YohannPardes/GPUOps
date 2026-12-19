Lesson: Conclusion

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: unknown

It actually was: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: VRAM used stays under 80% of total for 15 minutes; GPU utilization stays under 40% for 15 minutes; No throttle reason is reported

Applies when: The GPU utilization is consistently low (under 40%) and VRAM usage is stable and under 80% of total for at least 15 minutes.; No throttling reasons are reported.; CPU utilization is moderate and not saturated.

Does not apply when: The GPU utilization is low due to a completed job or idle state.; The VRAM usage is low due to a job that does not require much memory.; The CPU utilization is low, and the job is not actively processing data.

Next time: If the GPU utilization is consistently low and VRAM usage is stable and under 80% of total for at least 15 minutes, and no throttling reasons are reported, it is likely that the job is idle or has completed, and the GPU is not being utilized for any active processing.