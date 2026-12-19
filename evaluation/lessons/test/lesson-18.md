Lesson: Conclusion

Symptoms: node is idle; no processes or jobs assigned

I concluded: insufficient_evidence

It actually was: The node is not idle. The GPU is consistently utilizing over 90% of its capacity, VRAM usage is stable and under 80% of total VRAM, and there are no throttle reasons reported. This indicates the node is actively working, and the lack of visible processes or jobs may be due to internal or hidden workloads, or a misconfiguration in how processes are reported.

What tells them apart: GPU utilization stays above 90% for 15 minutes; VRAM used stays at 56320.0 MB (70% of total 81920.0 MB) for 15 minutes; No throttle reason is reported; CPU usage stays around 10% for 15 minutes

Applies when: GPU utilization is consistently high (above 90%) for a significant period; VRAM usage is stable and under 80% of total VRAM; No throttle reasons are reported; CPU usage is low and stable

Does not apply when: If the GPU utilization is low or fluctuating; If VRAM usage is increasing over time; If throttle reasons are reported; If CPU usage is high and fluctuating

Next time: If the GPU is consistently utilizing over 90% of its capacity, VRAM usage is stable and under 80% of total VRAM, and there are no throttle reasons reported, the node is likely actively working and not idle.