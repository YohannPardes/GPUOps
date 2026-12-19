Lesson: Memory Leak on GPU 0 of a Two-GPU Server

Symptoms: memory_used_mb is approaching memory_total_mb; no active jobs found

I concluded: cuda_oom: cuda_oom

It actually was: memory_leak: VRAM on GPU 0 of the two-GPU server has grown for a quarter of an hour and is about to run out.

What tells them apart: VRAM used has been increasing over the last 15 minutes, reaching 23552.0 MB, which is close to the memory_total_mb of 24576.0 MB.; Memory_used_mb has been growing steadily, with no active jobs found on the node.; Throttling is not reported, and temperature and power usage are stable.

Applies when: VRAM used stays under 80% of total for 15 minutes (e.g., 19260 MB or less).; No throttle reason is reported.; CPU and RAM usage are stable, with no indication of CPU bottleneck or memory leak.

Does not apply when: VRAM used exceeds 80% of total for more than 15 minutes.; Throttle reason is reported.; CPU or RAM usage is high or unstable.

Next time: If VRAM usage increases steadily over time without active jobs or throttle reasons, it indicates a memory leak.