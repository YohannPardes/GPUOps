Lesson: Conclusion

Symptoms: GPU usage fell to zero

I concluded: The GPU dropped to idle because its job finished; nothing failed.

It actually was: unknown

What tells them apart: GPU utilization stayed under 2% for 15 minutes; VRAM used stayed under 1% of total for 15 minutes; No throttle reason is reported; CPU usage stayed under 11% for 15 minutes

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; CPU usage stays under 10% for 15 minutes

Does not apply when: If the job was actively running and the GPU utilization was expected to be higher; If the job was paused or waiting for input, but the GPU utilization was still expected to be non-zero

Next time: If the GPU utilization drops to near zero, VRAM usage remains stable, and there are no signs of throttling or bottlenecks, it is likely that the job has completed or exited normally.