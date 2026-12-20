Lesson: Memory Leak on GPU 0

Symptoms: VRAM on GPU 0 of the two-GPU server has grown for a quarter of an hour and is about to run out.

I concluded: cuda_oom: cuda_oom

It actually was: memory_leak: VRAM on GPU 0 of the two-GPU server has grown for a quarter of an hour and is about to run out.

What tells them apart: memory_used_mb increased from 8704.0 MB to 23552.0 MB over 30 minutes; memory_used_max_mb increased from 9130.67 MB to 23552.0 MB over 30 minutes; memory_total_gb is 24.0 GB

Applies when: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Does not apply when: GPU utilization drops significantly while VRAM usage continues to rise; memory_used_mb increases beyond 90% of memory_total_gb within 10 minutes

Next time: If VRAM usage on a GPU increases steadily over time without any throttle reasons reported, it indicates a memory leak rather than a CUDA out of memory error.