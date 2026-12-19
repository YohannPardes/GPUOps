Lesson: Conclusion

Symptoms: node_offline

I concluded: node_offline

It actually was: node_offline

What tells them apart: VRAM used stays under 80% of total for 15 minutes; no throttle reason is reported

Applies when: The node stops reporting, but the GPU metrics are still being reported.; VRAM usage remains under 80% of total for a sustained period.; No throttle reasons are reported.

Does not apply when: The node stops reporting and the GPU metrics stop being reported as well.; VRAM usage exceeds 80% of total for a sustained period.; Throttle reasons are reported (thermal or power throttling).

Next time: If the node stops reporting but the GPU metrics are still being reported, it is likely a network or system issue rather than a hardware failure. Check the network connectivity and system logs for further clues.