Lesson: Conclusion

Symptoms: lab-server GPU 0 is almost out of memory and still climbing.

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used on GPU 0 increased from 8.1 GB to 23.0 GB over the last 15 minutes, while memory_total_gb is 24.0 GB.; VRAM used continues to grow over time, reaching 23.5 GB at the end of the 15-minute window.; No throttling is reported during this time.; CPU usage remains stable and under 11.5% throughout the period.

Applies when: VRAM used stays under 80% of total for 15 minutes (it was under 80% at the start but climbed to 95.8% by the end).; No throttling reason is reported (the GPU is not throttling due to thermal or power limits).; CPU usage remains stable and low (CPU is not a bottleneck).

Does not apply when: If the VRAM usage had spiked suddenly and then dropped (indicating a temporary allocation issue).; If the VRAM usage had stabilized at a high level but not exceeded the total memory.; If the job had failed due to a known bug or misconfiguration, not memory usage.

Next time: If VRAM usage continues to grow over time and approaches or exceeds the total memory, it indicates a memory leak, not a CUDA out of memory (OOM) error.