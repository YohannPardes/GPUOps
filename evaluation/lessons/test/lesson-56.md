Lesson: Conclusion

Symptoms: The node 'cloud-a100' has been running for hours with GPU utilization at 92.1% mean, but no job is reported as being processed.

I concluded: unknown

It actually was: unknown

What tells them apart: GPU utilization stays above 91% for 15 minutes; VRAM used stays at 68.75% of total VRAM for 15 minutes; No throttling reason is reported; CPU usage stays under 11%; RAM used stays under 25% of total RAM

Applies when: GPU utilization is consistently above 90% for more than 10 minutes; VRAM used stays under 80% of total VRAM for 15 minutes; No throttling reason is reported; CPU usage stays under 20%; RAM used stays under 30% of total RAM

Does not apply when: If the GPU utilization is above 90% but VRAM usage is under 80% and no throttling is reported; If the GPU is not being used for any job

Next time: If the GPU is consistently busy (utilization above 90%) but no job is being processed, and VRAM usage is under 80% with no throttling, it is likely that the GPU is being used for a background process or the job is not being scheduled properly.