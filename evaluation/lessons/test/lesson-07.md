Lesson: Conclusion

Symptoms: lab-server GPU 0 is almost out of memory and still climbing.

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Applies when: VRAM usage increases over time while the workload remains the same; no throttling or temperature spikes are reported; VRAM usage approaches or exceeds the total VRAM capacity

Does not apply when: VRAM usage is due to a known and expected workload increase; VRAM usage is due to a temporary spike that resolves quickly; VRAM usage is due to a known bug or configuration error in the job

Next time: If VRAM usage increases over time while the workload remains the same and no throttling or temperature spikes are reported, it is likely a memory leak.