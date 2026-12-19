Lesson: Conclusion

Symptoms: GPU usage fell to zero

I concluded: The GPU dropped to idle because its job finished; nothing failed.

It actually was: unknown

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; GPU utilization stays under 10% for 15 minutes

Applies when: GPU utilization stays under 10% for 15 minutes; VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Does not apply when: The job is expected to finish and the GPU is idle; The GPU is not assigned to any job; The job is in a state of waiting or pause

Next time: If the GPU utilization is consistently low and no throttle reasons are reported, and VRAM usage is stable and under 80% of total, it is likely that the job has completed or exited normally, and the GPU is idle.