Lesson: Warm GPU without throttle reasons is healthy

Symptoms: GPU usage fell to zero

I concluded: other: The job may have completed or exited normally, leading to zero GPU usage.

It actually was: unknown: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: GPU utilization stayed around 1.6% to 2.3% over the last 15 minutes; Memory usage remained stable at 0.8 GB (819.2 MB), which is well under the total memory available (32,768 MB); GPU temperature stayed within the normal range (40.2–41.8°C), and there were no thermal throttling reasons reported; Power usage was within the normal range (55.2–60.3 W), and there were no power throttling reasons reported

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; GPU utilization is low but stable

Does not apply when: GPU utilization drops to zero without explanation; Memory usage grows over time; Throttling reasons are reported

Next time: If the GPU is warm, memory usage is stable, and there are no throttle reasons reported, it is likely that the GPU is idle but healthy.