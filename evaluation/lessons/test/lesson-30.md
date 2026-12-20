Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU usage fell to zero

I concluded: other: The job may have completed or exited normally, leading to zero GPU usage.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization stayed below 3% over the last 15 minutes; Memory usage remained stable at 0.8 GB (which is 2.5% of the total memory); GPU temperature stayed within the normal range (40.2–41.8°C); No thermal or power throttling reasons were reported; Power usage was within the normal range (51.8–63.1 W)

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; GPU utilization stays below 5% for 15 minutes

Does not apply when: GPU utilization drops to zero without job completion; Memory usage grows over time; Throttling reasons are reported

Next time: If the GPU remains warm, with stable memory usage and no throttling reasons reported, it is a sign of a healthy GPU and no active workload. The job may have completed or exited normally, leading to zero GPU usage.