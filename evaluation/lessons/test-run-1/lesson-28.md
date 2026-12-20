Lesson: Memory Leak on GPU 0 of a Two-GPU Server

Symptoms: memory_used_mb is approaching memory_total_mb; no active jobs found

I concluded: cuda_oom: cuda_oom

It actually was: memory_leak: VRAM on GPU 0 of the two-GPU server has grown for a quarter of an hour and is about to run out.

What tells them apart: memory_used_mb has been increasing over time, reaching 23552.0 MB; memory_used_max_mb has been increasing, reaching 23552.0 MB; no active jobs were found on the node; CPU and RAM usage are stable

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; no active jobs are running

Does not apply when: active jobs are running; throttle reasons are reported; VRAM used is consistently at or above 80% of total for a longer period

Next time: If VRAM usage is increasing over time and no active jobs are running, it is likely a memory leak on the GPU.