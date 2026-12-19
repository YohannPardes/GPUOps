Lesson: Conclusion

Symptoms: Memory usage on GPU 0 is increasing and nearing the total memory capacity (24.0 GB).

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU utilization stays under 15%

Does not apply when: VRAM used exceeds 80% of total within 15 minutes; throttle reasons are reported; CPU utilization exceeds 15%

Next time: If VRAM usage increases over time but remains under 80% of the total memory for at least 15 minutes, and no throttle reasons are reported, and CPU utilization remains below 15%, it is likely a memory leak rather than a CUDA out of memory error.