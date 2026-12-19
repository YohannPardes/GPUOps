Lesson: Lesson for Future Self

Symptoms: memory_used_mb is approaching memory_total_mb; no active jobs found

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used has been increasing over time, reaching 23552.0 MB, which is close to the total VRAM of 24576.0 MB; no active jobs were found on the node; CPU and RAM usage are stable, with no indication of CPU bottleneck or memory leak; no throttle reason is reported

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; CPU and RAM usage are stable; no active jobs are running

Does not apply when: if the VRAM usage was due to a known job or background process; if the VRAM usage was due to a temporary spike; if the VRAM usage was due to a known bug or configuration error

Next time: If VRAM usage is increasing over time and no active jobs are running, it is likely a memory leak on the GPU.