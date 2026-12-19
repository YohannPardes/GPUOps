Lesson: Conclusion

Symptoms: Node stopped reporting

I concluded: node_offline

It actually was: node_offline

What tells them apart: The node cloud-a100 stopped reporting at 2026-12-19T11:47:00Z.; The latest telemetry for the node shows no signs of hardware or software failure, with GPU memory usage under 80% and no throttle reasons reported.

Applies when: The node stops reporting, and the GPU memory usage stays under 80% of total for 15 minutes.; No throttle reason is reported.

Does not apply when: The node stops reporting due to a hardware error or a software crash.; The GPU memory usage exceeds 80% of the total and continues to grow over time.

Next time: If a node stops reporting and the GPU memory usage remains under 80% of the total with no throttle reasons reported, it is likely a connectivity or status issue rather than a hardware or software failure.