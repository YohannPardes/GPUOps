Lesson: Conclusion

Symptoms: Memory usage on GPU 0 is increasing and nearing the total memory capacity (24.0 GB).

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Applies when: VRAM usage is increasing over time, but it does not exceed 80% of the total VRAM; no throttling is reported

Does not apply when: VRAM usage exceeds 80% of the total VRAM and the job fails or stalls; GPU shows signs of throttling

Next time: If VRAM usage is increasing over time but remains under 80% of the total VRAM, and no throttling is reported, it is more likely a memory leak rather than a CUDA out of memory error.