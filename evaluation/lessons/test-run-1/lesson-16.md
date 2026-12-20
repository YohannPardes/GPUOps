Lesson: Memory Leak on GPU 0 of a Two-GPU Server

Symptoms: memory_used_mb is approaching memory_total_mb; no active jobs found

I concluded: cuda_oom: cuda_oom

It actually was: memory_leak: VRAM on GPU 0 of the two-GPU server has grown for a quarter of an hour and is about to run out.

What tells them apart: memory_used_mb has been increasing over time, reaching 23552.0 MB; memory_total_mb is 24576.0 MB

Applies when: memory_used_mb is increasing over time; no active jobs found; no throttle reason is reported

Does not apply when: VRAM used is stable or decreasing; active jobs are running and using VRAM; throttling is reported

Next time: If VRAM usage is increasing over time and no active jobs are running, it is likely a memory leak on the GPU.