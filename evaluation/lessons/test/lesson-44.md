Lesson: Conclusion

Symptoms: Node stopped reporting

I concluded: node_offline

It actually was: node_offline

What tells them apart: The node cloud-a100 stopped reporting at 2026-12-19T11:47:00Z, and no telemetry data was collected after that time. The last telemetry data shows the node was online and functioning normally before the last seen timestamp.

Applies when: The node stops reporting without any signs of hardware or software failure.; The GPU memory usage remains under 80% of total for at least 15 minutes.; No throttling reasons are reported.; The node was not offline before the last seen timestamp.

Does not apply when: The node was offline due to a hardware or software failure.; The GPU memory usage exceeded 80% of total for a prolonged period.; Throttling reasons were reported.; The node was offline before the last seen timestamp.

Next time: If a node stops reporting without any signs of hardware or software failure, and the GPU memory usage remains under 80% of total for at least 15 minutes, it is likely that the node was simply disconnected or the connection was lost, and not due to a hardware or software failure.