Lesson: Conclusion

Symptoms: Both GPUs on lab-server show 0% usage. Is the server broken?

I concluded: The lab-server is not broken. The GPUs are idle and not being utilized for any active workloads. The low GPU utilization and memory usage, combined with stable CPU and RAM usage, indicate that no jobs are currently running on the node. There is no evidence of hardware errors, throttling, or memory leaks. The observed metrics align with the scenario where the node is simply not in use.

It actually was: unknown

What tells them apart: VRAM used stays under 80% of total for 15 minutes; No throttle reason is reported; CPU and RAM usage are stable

Applies when: GPU memory usage remains under 80% of total for 15 minutes; No signs of throttling, overheating, or hardware errors; CPU and RAM usage are stable and low

Does not apply when: GPU memory usage exceeds 80% of total for a prolonged period; Signs of throttling, overheating, or hardware errors; CPU or RAM usage is high or fluctuating

Next time: If GPU memory usage remains under 80% of total for 15 minutes, and there are no signs of throttling, overheating, or hardware errors, and CPU and RAM usage are stable and low, it is likely that no active workloads are running on the node.