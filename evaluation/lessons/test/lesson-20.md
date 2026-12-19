Lesson: Conclusion

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: unknown

It actually was: The workstation's GPU dropped to idle because its job finished; nothing failed.

What tells them apart: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; CPU utilization is moderate (mean 10.0%)

Applies when: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; CPU utilization is moderate (mean 10.0%)

Does not apply when: If the job was actively running and the GPU utilization was low due to a bottleneck, but the VRAM usage was high or the CPU was saturated; If the job was running and the GPU utilization was low due to a bug in the job's code or configuration

Next time: If the GPU utilization is low, VRAM usage is stable and under 80% of total, and there is no throttling, the most likely explanation is that the job has finished or the input pipeline is not feeding data efficiently to the GPU.