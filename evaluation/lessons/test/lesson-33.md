Lesson: Lesson for Future Self

Symptoms: GPU utilization is 0%; Minimal GPU memory usage

I concluded: unknown

It actually was: Someone sees zero GPU use on the two-GPU server, but no job is queued for it and both GPUs idle normally.

What tells them apart: GPU utilization for both GPUs on lab-server stays under 1% for 15 minutes; GPU memory usage remains constant at 512 MB for both GPUs over the last 15 minutes; No throttle reasons are reported for either GPU

Applies when: GPU utilization stays under 1% for 15 minutes; GPU memory usage remains constant at 512 MB for both GPUs over the last 15 minutes; No throttle reasons are reported

Does not apply when: Jobs are queued but not assigned to the GPUs; GPU utilization spikes due to a hidden workload; GPU memory usage grows over time while the work stays the same

Next time: If no jobs are queued, and GPU utilization and memory usage remain constant and low, then the GPUs are idle and not being utilized due to lack of work or scheduling issues.