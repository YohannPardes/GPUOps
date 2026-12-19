Lesson: Conclusion

Symptoms: GPU usage fell to zero

I concluded: The GPU dropped to idle because its job finished; nothing failed.

It actually was: unknown

What tells them apart: GPU utilization stayed under 2% for 15 minutes; VRAM used stayed under 10% of total for 15 minutes; No throttle reason is reported; CPU usage stayed under 11% for 15 minutes

Applies when: VRAM used stays under 10% of total for 15 minutes; No throttle reason is reported; CPU usage stays under 11% for 15 minutes

Does not apply when: If the GPU utilization drops to zero due to a hardware error or a job crash, but the memory and temperature readings remain normal; If the job is paused or suspended, but the system telemetry shows no signs of failure or error

Next time: If the GPU utilization drops to zero, and VRAM usage remains stable, with no signs of throttling or hardware errors, the most likely explanation is that the job has completed or exited normally.