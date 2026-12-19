Lesson: Conclusion

Symptoms: node is idle; no processes or jobs assigned

I concluded: false

It actually was: The node is not idle. The GPU is utilizing over 90% and VRAM usage is stable with no throttle reasons reported. The CPU usage is also low, but not high enough to indicate a bottleneck. The node is actively working, and the apparent 'idle' state is likely due to the absence of visible processes or jobs, not due to inactivity.

What tells them apart: GPU utilization stays above 90% for 15 minutes; VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; CPU usage stays under 20% for 15 minutes

Applies when: GPU utilization stays above 90% for 15 minutes; VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; CPU usage stays under 20% for 15 minutes

Does not apply when: If the GPU utilization drops below 50% and VRAM usage increases over time; If the node is offline or not reporting data; If the GPU is throttling due to thermal or power limits; If the CPU usage is consistently above 80%

Next time: If the GPU is utilizing over 90% and VRAM usage is stable with no throttle reasons reported, the node is actively working and not idle. The absence of visible processes or jobs does not necessarily indicate inactivity.