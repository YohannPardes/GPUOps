Lesson: Lesson: Distinguishing Normal Job Completion from System Failure

Symptoms: GPU usage fell to zero

I concluded: The GPU dropped to idle, suggesting the job may have completed or exited normally.

It actually was: The job finished normally, and the GPU was idle as a result, not due to a system failure or error.

What tells them apart: GPU memory usage remained stable; GPU temperature and power were within normal ranges; No signs of memory leaks, thermal throttling, or power throttling

Next time: When GPU usage drops to zero with stable memory, temperature, and power, and no other system errors are reported, it may simply indicate that the job has completed, not a system failure. Always consider the possibility of normal job termination before diagnosing a hardware or software issue.