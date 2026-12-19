Lesson: Conclusion

Symptoms: Both GPUs on lab-server show 0% usage. Is the server broken?

I concluded: unknown

It actually was: unknown

What tells them apart: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported

Applies when: The GPU utilization remains consistently low (under 2%) for at least 15 minutes; VRAM usage stays under 80% of total for the same duration; No signs of throttling or hardware errors are reported; No active jobs are running on the node

Does not apply when: The GPU utilization spikes to high levels (over 80%) for a short period; VRAM usage increases rapidly and exceeds 80% of total; Throttling or hardware errors are reported; Active jobs are running on the node, and the GPU utilization is high

Next time: If the GPU utilization remains consistently low and VRAM usage stays under 80% of total for at least 15 minutes, and no active jobs are running, it is likely that the node is idle or not being utilized for some reason.