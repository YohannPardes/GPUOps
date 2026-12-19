Lesson: Conclusion

Symptoms: GPU utilization low (under 40%); Node's CPU is saturated (over 90%); Training or inference is much slower than expected

I concluded: unknown

It actually was: no job is running on the node, and both GPUs are idle normally

What tells them apart: GPU utilization stays under 40% for 15 minutes; No throttling reason is reported; Memory used on both GPUs stays under 1.5% of total; Node's CPU usage is at 8.96% mean

Applies when: GPU utilization remains consistently low (under 40%) for at least 15 minutes; No throttling reasons are reported; Memory usage on GPUs stays under 1.5% of total for 15 minutes; CPU usage is not saturated (under 90%)

Does not apply when: If the GPU utilization spikes and then drops, or if the GPU is idle due to a queued job; If the CPU usage is high but the GPU utilization is also high; If the memory usage on the GPU increases over time, indicating a memory leak

Next time: If the GPU utilization remains consistently low and no throttling or memory issues are reported, it is likely that the GPU is idle due to no active job or workload.