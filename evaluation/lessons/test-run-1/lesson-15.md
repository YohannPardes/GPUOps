Lesson: Memory Usage on GPU 0 is Increasing and Approaching Total Capacity

Symptoms: Memory usage on GPU 0 is increasing and nearing the total memory capacity (24.0 GB).

I concluded: cuda_oom: cuda_oom

It actually was: memory_leak: VRAM on GPU 0 of the two-GPU server has grown for a quarter of an hour and is about to run out.

What tells them apart: Memory used (MB): Increased from 8,704 MB to 23,552 MB over 30 minutes.; Memory total (MB): 24,000 MB.; Memory used percentage: Approaching 100% of total memory.; GPU utilization: High and consistent (mean 65.1%).; Throttling: No throttling reported.

Applies when: VRAM used stays under 80% of total for 15 minutes: Not applicable, as VRAM usage exceeded 80% for a significant portion of the time.; No throttle reason is reported: True, as no throttling was reported.

Does not apply when: Memory usage is stable or decreasing: Not applicable, as memory usage was increasing.; Throttling is reported: Not applicable, as no throttling was reported.; Memory usage is under 80% of total for 15 minutes: Not applicable, as VRAM usage exceeded 80% for a significant portion of the time.

Next time: If VRAM usage on a GPU is increasing and nearing the total memory capacity, it indicates a memory leak or an application that is not efficiently managing memory.