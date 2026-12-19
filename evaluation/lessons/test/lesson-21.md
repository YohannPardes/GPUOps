Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU usage fell to zero

I concluded: other: The job may have completed or exited normally, leading to zero GPU usage.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization stayed below 3% over the last 15 minutes; GPU memory usage remained stable at 0.8 GB (which is 2.5% of the total 32 GB memory); GPU temperature stayed within the normal range (40.2–41.8°C); No thermal or power throttling reasons were reported

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported

Does not apply when: GPU utilization drops to zero without job completion; Memory usage grows over time

Next time: If the GPU is warm, memory usage is stable, and there are no throttling reasons reported, it is likely that the GPU is idle and not experiencing any issues. This is a normal state when the job has completed or exited normally.