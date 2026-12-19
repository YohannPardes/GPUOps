Lesson: Conclusion

Symptoms: GPU utilization low (under 40%); Node's CPU is not saturated (under 10%); No throttling reported

I concluded: insufficient_evidence

It actually was: unknown

What tells them apart: GPU utilization stays under 40% for 15 minutes; No throttling reason is reported; Memory used on both GPUs stays under 1.5% of total; Node's CPU usage is at 8.96% mean

Applies when: GPU utilization remains consistently low (under 40%) for at least 15 minutes; No throttling reasons are reported; Memory usage on GPUs stays under 1.5% of total; CPU usage is not saturated (under 10%)

Does not apply when: If the GPU utilization spikes and then drops, or if the job is known to be idle or paused; If the GPU memory usage grows over time while the job is running; If the CPU usage is high and the job is expected to be CPU-bound

Next time: If both GPUs show low utilization and no throttling, and the CPU is not saturated, it is likely that the GPU is idle or the job is not running on the node.