Lesson: Conclusion

Symptoms: Memory usage on GPU 0 is increasing and nearing the total memory capacity (24.0 GB).

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Does not apply when: Memory usage is growing rapidly and exceeds 80% of total; Throttle reasons are reported

Next time: If VRAM usage stays under 80% of the total memory for 15 minutes and no throttle reasons are reported, it is unlikely that the job is requesting more memory than is available. This suggests that the issue is more likely a memory leak or a different cause.