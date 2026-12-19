Lesson: Conclusion

Symptoms: GPU utilization low (under 40%); Node's CPU is saturated (over 90%); Training or inference is much slower than expected

I concluded: unknown

It actually was: no job is queued for the node and both GPUs are idle normally

What tells them apart: GPU utilization stays under 40% for 15 minutes; No throttling reason is reported; VRAM used stays under 1.5% of total

Applies when: GPU utilization stays under 40% for 15 minutes; No throttling reason is reported; VRAM used stays under 1.5% of total; CPU usage is under 10%

Does not apply when: If the GPU utilization spikes above 40% and remains high; If the CPU usage is over 90%; If VRAM used grows over time; If throttling reasons are reported

Next time: If GPU utilization remains consistently low (under 40%) for 15 minutes, and no throttling is reported, and VRAM usage is low, it is likely that the GPU is idle and not being used by any job. Check if any job is running or queued for the node.