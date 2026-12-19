Lesson: Conclusion

Symptoms: memory_used_mb is approaching memory_total_mb; no active jobs found

I concluded: memory_leak

It actually was: memory_leak

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported; memory_used_mb keeps growing over time while the work stays the same

Applies when: VRAM used increases over time and approaches 80% or more of the total VRAM; No active jobs are found, but VRAM usage is increasing; No throttling or temperature issues are reported

Does not apply when: The VRAM usage is stable or decreasing, even if it is near the limit; There are active jobs running, and VRAM usage is increasing due to job requirements; Throttling or temperature issues are reported

Next time: If VRAM usage is increasing over time and no active jobs are found, it is likely a memory leak, not a CUDA out-of-memory issue.